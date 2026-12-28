# program_exec: run a Unison program's real kernels on a GPU

How close is the simulator's prediction for one iteration of a few layers to the time the engine's real kernels take? This package answers
that. `simulator unison-export` writes the compiled program, on one concrete batch, as JSON: the execution IR. The package then launches the
real kernel behind every call, in recorded order, times each one, and puts the times beside the prediction. It can also run the program at
the static addresses that `launcher/memory_layout.py` assigns, and check the result bit for bit.

In a TP deployment every rank has its own IR, process and GPU, and the all-reduces between them are real. The code knows kernels, not
models: the model only decides which program is exported. The exporter itself currently has one model, GLM-5.3-Flash
(`--model glm53-flash-tp`).

## Run it

```bash
# CPU: build the simulator, export the IR, check adapters and shapes
uv run python -m profiling.program_exec.launch export profiling/program_exec/cases/glm53_flash.json \
    --output logs/program_exec/l3_mixed --set layer=3 --set call_backends= --set requests=512 --set prefill_tokens=4096
# GPU, through Slurm: smoke test, timing and comparison table for each directory; one failure does not stop the others
sbatch --time=00:10:00 profiling/program_exec/run.sbatch logs/program_exec/l3_mixed [more directories ...]
# CPU: which ops have an adapter
uv run python -m profiling.program_exec.coverage [--json]
```

Submit from the repo root, after `logs/program_exec/` exists: the job log goes there. The table is `DIR/comparison.md`, with all fields in
`DIR/comparison.json`. Measurements stay in `DIR`; none go to the profile DB.

`run.sbatch` wraps these commands. `run` must be inside a Slurm job and uses the profiler image of the case's `profile_env`:

| Command | Writes |
|---|---|
| `launch run DIR --mode smoke` | `smoke.json`: every adapter prepared once, then the whole program run and checked, no timings |
| `launch run DIR --mode layer [--iterations 140] [--isolated-repeats 3]` | `layer.json`: all timings |
| `launch report DIR` (CPU) | `comparison.json`, `comparison.md` from `layer.json` |

`MODES=layer sbatch ...` skips the smoke test. `RUN_ARGS="--iterations 70"` passes flags to `launch run`.

### Export parameters

`--set NAME=VALUE` overrides an entry of the case's `export` block; each entry is a flag of `simulator unison-export`.

| Name | Meaning |
|---|---|
| `layer`, `layer_count` | first layer, and how many consecutive layers |
| `requests`, `context_length` | decode requests (one token each), and the context length of each |
| `prefill_tokens`, `prefill_prefix` | tokens of the one prefill chunk (0: none), and tokens of that request already in the cache |
| `tp_size` | TP ranks; above 1, give the job as many GPUs (`sbatch --gres=gpu:N`) |
| `call_backends` | `call name=backend`, comma-separated: replaces the default backend of a call. A name the program does not record is an error |
| `mla_layout_copies`, `kda_qkv_copies`, `moe_input_copy`, `router_gate_once` | which kernel path of the engine to follow |
| `moe_tile_tokens` | tile of the fused MoE, for its workspace size; needed by `launch static` |

The kernel path (`call_backends` and the row below it) must match the vLLM in the measured image. The case file matches vLLM 5629b2614:

- no copy after the MLA absorb or at the attention output;
- no copy of q/k/v before FlashKDA, and FlashKDA for the KDA prefill;
- one router gate per layer;
- no `moe.routed_scale_transpose`, a transpose of the quantization scale before the fused MoE. Without it in the program, the fused MoE
  adapter launches the transpose itself when the scale it gets needs one.

The case sets `call_backends` to `kda.chunk_prefill=flashkda`, so a range without a KDA layer, such as layer 3 alone, needs
`--set call_backends=`.

## Files

| File | Content |
|---|---|
| `simulator/engine/src/unison/export.rs` | the IR format (described in the file header) and the exporter |
| `launch.py`, `run.sbatch` | host entry point, and the Slurm job around it |
| `worker.py` | entry point inside the image for `launch run` |
| `ir.py` | reads the IR, resolves views, substitutes placeholders, runs the checks that need no GPU |
| `adapters/` | one adapter per (kind, backend), or per group of them for a compound op, built on the preparation and launch code of `profiling/runners`. `base.py` interface; `common.py` GEMM, quantization, mHC, MoE; `kda.py`; `dsa.py`; `comm.py` all-reduce |
| `executor.py` | binds tensors and runs. Input ports are the same at the start of every run, parameters and request state persist across runs, activations pass between calls as the IR says |
| `group.py` | the TP group: synchronization, exchange of results, shared communication workspace |
| `measure.py` | the timings: isolated, serial, and serial with a synchronization or an L2 clear before each segment |
| `report.py` | the comparison table |
| `static_executor.py`, `static_run.py` | [static-address execution](#static-address-execution) |
| `coverage.py` | reads the source of `simulator/engine/src/op/` and counts the ops and kinds that have an adapter |
| `cases/*.json` | one deployment: export parameters, profiler environment, substitution table (empty for GLM-5.3-Flash) |
| `CALLING.md` | how to call each GLM-5.3-Flash kernel: import path, layouts, in-place writes, weight preparation, tuning |

`coverage` prints an upper bound: a kind counts when any one of its backends has an adapter, and an adapter may still refuse a shape. It
lists last the ops whose kernels it cannot find in the source.

## Slots and launches

A call has one or more slots. The compound op `kpool_sparse_mla`, for example, has an index remap and an attention. A slot has one or more
launches. On the Rust side, `BuiltOp::launches_slot` says whether a slot launches in this iteration, and `BuiltOp::slot_launches` lists the
Input of each launch and how often the whole group repeats (by default one launch, once).

The table has one row per slot. Its predicted and isolated times are the sum over the launches × the repeat count.

## Read the comparison table

`report.py` prints Chinese column headings, so columns are named here by their field in `comparison.json`. The columns of `comparison.md`
follow this order. The JSON is in ms, the Markdown in µs.

| Field | Meaning |
|---|---|
| `call`, `kernel` | the call, and the kind/backend that ran |
| `status` | `real`: the IR names the real kernel. `substituted`: a real kernel took the place of a placeholder. `placeholder`: still a placeholder. `extra`: a launch the IR does not have (a cast, a copy, or a companion kernel that the runner filters out by name) |
| `launches` | kernels captured in one run |
| `sim_ms` | the simulator's prediction for this iteration, from the profile DB. A `*` in the Markdown (`sim_exact_row` false) means the Input is not on a grid point, so the value is interpolated or extrapolated |
| `db_ms` | the profile DB row of the kernel that ran, with the same arguments. Equal to `sim_ms` unless the call is `substituted` |
| `isolated_ms` | the registered runner in the same process and image: its own operands, L2 cleared before each launch. Median of the repeats. Empty for a kernel without an L1 kind |
| `serial_ms` | the whole program back to back, caches not cleared, CUPTI records split by call |
| `serial_clear_l2_ms` | the operands of the serial run, but synchronized and L2 cleared before each segment |

The last two Markdown columns are percentage changes: `isolated_ms` against `db_ms`, then `serial_ms` against `isolated_ms`. The final row
sums only the rows that have `db_ms`, `isolated_ms` and `serial_ms`, so its totals are comparable. `serial_synced_ms` (synchronized, L2 not
cleared) is only in the JSON.

What changes between two columns:

- isolated / DB: image, driver and time of measurement.
- serial with L2 cleared / isolated: operands and layouts.
- serial / serial with L2 cleared: cache state, synchronization, and having the neighbouring kernels next to it.

This says what differs between the columns, not what causes the gap of a particular kernel.

`layer.span` runs from the first kernel of one pass to the first of the next. It includes the gaps between kernels, so it grows when the
host launches more slowly than the GPU runs.

## Several ranks

- `export` writes one `ir.rank<r>.json` per rank. Calls inside a `dsl::per_rank` region differ between ranks (with EP each rank has only its
  own experts, and rank 0 has the highest load); the rest are the same. `ir.validate_group` checks on the CPU that the kernel sequence, the
  communication arguments and the group size agree.
- The ranks synchronize through gloo before each capture, and in segment-by-segment captures again before each communication segment. In a
  back-to-back run an all-reduce's time includes waiting for the other ranks, so it differs by rank. The smallest one is closest to the
  communication itself.
- Before a back-to-back run, a matrix multiply (not timed) holds the GPU until the host has queued all passes. Without it, in a batch of
  very short kernels the GPU waits for the host, and the all-reduce also counts how fast each rank's host is. The all-reduce values in the
  `serial_clear_l2` and `serial_synced` columns still include the difference in launch time between ranks: do not read them as communication
  time.
- The predicted and isolated all-reduce times follow the registered runner (for MNNVL, the mean over a CUDA-graph replay on the slowest
  rank), not the CUPTI time of one launch.
- Each rank gets a `comparison.rank<r>.*`. `comparison.*` covers the group: totals per layer, communication apart from the rest, with the
  value of each rank.

## Static-address execution

This checks that a program still computes the same bits when every tensor and workspace sits at a precomputed address. The layout code is
the one behind `python -m launcher export ... --layout`.

### The three regions

| Region | JSON name | Holds | Sharing |
|---|---|---|---|
| Held | `held` | parameters, request state, workspaces whose content must survive | never shared |
| Fixed | `fixed` | workspaces that need a constant address but not their content | one buffer per workspace name, for all calls that use it |
| Pool | `pool` | activations, input ports and the workspaces of a single launch | buffers whose lifetimes do not overlap share bytes |

`export` writes `listing.rank0.json` beside the IR: the bytes and lifetime of every tensor and the workspace of every kernel, with the IR's
tensor ids. The addresses come from it.

### Run it

```bash
# CPU. moe_tile_tokens is the tile FlashInfer's autotuning picks; it depends on the shape
uv run python -m profiling.program_exec.launch export profiling/program_exec/cases/glm53_flash.json \
    --output logs/program_exec/l3 --set layer=3 --set call_backends= --set requests=512 --set moe_tile_tokens=32
# Inside a Slurm job with one GPU; the program must have a single rank
uv run python -m profiling.program_exec.launch static logs/program_exec/l3 compare moe propagate counterexample
```

`compare` always runs; the other stages are optional. The output is `DIR/static.<stages joined by ->.json`, and the exit code is nonzero
when a check fails.

| Stage | What it does |
|---|---|
| `compare` | three runs with ordinary allocation and three at static addresses; compares every call's outputs, the output ports and the request state bit for bit |
| `moe` | the fused MoE's workspace size and tactic, and whether it really uses a workspace given from outside |
| `propagate` | shows how far the differences of a nondeterministic call spread |
| `counterexample` | puts one buffer over another that is still alive; the comparison must fail |

### Measured result

Slurm job 33484, B200, GLM-5.3-Flash layer 3 (DSA) and layer 4 (KDA), pure decode with 512 / 768 / 1024 rows, vLLM 5629b2614, FlashInfer
0.7.3. The final hidden states and the request state differ from ordinary allocation by 0 bytes in all three cases: pool filled with 0xFF,
filled with 0x00, and filled with 0xFF again after each buffer's last use. With one buffer over a live one, the comparison fails.

Size of one layer in bytes. The request state has the size job 33484 actually built; the rest comes from the listing. The pool's peak equals
its lower bound.

| Layer | Rows | Held | Fixed | Pool |
|---|---:|---:|---:|---:|
| 3 (DSA) | 512 | 8,744,568,076 | 414,187,520 | 217,272,832 |
| 3 | 768 | 9,351,464,204 | 414,187,520 | 261,035,008 |
| 3 | 1024 | 9,958,360,332 | 414,187,520 | 438,258,176 |
| 4 (KDA) | 512 | 9,783,413,260 | 0 | 217,272,832 |
| 4 | 768 | 10,894,903,820 | 0 | 261,035,008 |
| 4 | 1024 | 12,006,394,380 | 0 | 438,258,176 |

### If you write framework code from the layout

- **Clear a workspace marked `zero_on_entry` before every launch.** `--memory` and `--layout` print the mark too. Here it is
  `multi_cta_counters` of the sparse MLA. It lives in the pool, where the previous user leaves other content. The other workspaces given
  from outside (`fi_sparse_mla`, `vllm_scratch`, `page_table`, `trtllm_moe`) give the same result filled with 0xFF or 0x00 and need no
  clearing.
- **Check the size of the fused MoE workspace yourself; one that is too small raises no error.** With 1 MiB less at 512 rows, the engine
  allocated another 106,692,608 bytes on its own and the result was the same. The tile sets the size: at 512 / 768 / 1024 rows the chosen
  tile is 32 / 32 / 64 and needs 189,313,536 / 219,096,064 / 382,339,584 bytes, as declared.
- **Size `block_table` by the engine's request limit.** The engine has one, shared by the pool cache, the MLA cache and all layers, with
  `max_num_reqs` rows. The listing counts the requests of the batch. The MLA adapter here builds a page table of its own with ordinary
  allocation, outside the three regions.
- **Size the request state from the engine.** The listing has it as unknown; the run lays it out at the size actually built.
- **`int64` tensors** appear in the IR as two fp32 columns. The byte count is right.
- **`dsa.glue.positions_to_int32` and `dsa.glue.seq_lens_plus_one` are missing from the layout.** They have no IR tensors, so the listing
  lacks their outputs (an int32 per row each), their workspace is unknown, and the run skips them. They work on batch metadata (positions
  and lengths), which the IR describes in the batch rather than as tensors. Adding them would mean new operands on the kernels that read
  them.
- **Two pool workspaces are laid out but not passed in**: `split_k` of the mHC kernel and `rstd` of the KDA gated norm. The adapters give
  the engine no buffer for them. `workspaces_given_from_outside` in the output lists the ones that are passed.

### Outputs that can only be copied into place

These engine functions allocate their own output and take no `out` argument, so the output is copied to its static address afterwards.
Avoiding the copy needs an engine change. All other outputs are written directly to their static address.

| Call | Engine function |
|---|---|
| `attn_mhc_post_pre`, `ffn_mhc_post_pre` (4 outputs) | `mhc_fused_post_pre_tilelang`. A variant overwrites `residual` in place but still allocates the other 3 outputs |
| `dsa.q_kv_a_norm` (2 parts) | `fused_q_kv_rmsnorm` |
| `dsa.indexer.k_norm`, `dsa.indexer.weight_scale` | `_fused_indexer_k_norm`, `_fused_indexer_weight_scale` (`torch.compile` functions) |
| `dsa.indexer.q_fwht_quant` (data and scale) | `fwht128_quant_fp8` |
| `dsa.indexer.mqa_logits_decode` | DeepGEMM `fp8_fp4_paged_mqa_logits` |
| `dsa.indexer.expand_pools` | `expand_pools_and_append_tail` |
| `kda.gated_norm` | `rms_norm_gated`. It writes back into its input's storage and allocates no output; the IR records a separate output tensor, hence the copy |

### What the workspace declarations rest on

- For kernels declared to need no workspace, from the second pass on, the torch allocator's peak beyond the outputs was 0 at all three row
  counts, and used memory outside torch did not change. The driver reports in steps of 2 MiB, so a smaller change would not show.
- The DeepGEMM library contains no names of CUDA allocation functions, so it can only get memory through torch.
- Kernels that these two layers did not run stay unknown.

Some memory appears only on the first pass and is not declared:

- The first cuBLAS matrix multiply takes 71,303,168 bytes outside torch, once per process.
- `dsa.indexer.head_weights` (768 rows) and `dsa.indexer.q_fwht_quant` (512 and 1024 rows) each took 2 MiB once.
- `dsa.indexer.k_norm` at 512 rows made 53 small allocations on the first pass and peaked at 132,644,864 bytes in the first static run, then
  0. Probably `torch.compile` compiling; not verified.

### Order of the top-k indices

`dsa.indexer.topk_decode` returns its indices in a different order on every run; the set chosen per row is the same. The order matters: the
sparse attention sums in that order, so the last bits of every later result change. Two runs with ordinary allocation already differ (job
33485, 512 rows: 676,708 of 33,554,432 bytes of the attention output and 2,111,243 of 4,194,304 bytes of the layer output). This is the
engine's own nondeterminism and has nothing to do with addresses.

The comparison therefore replaces this call's output with that of the first run, so that later calls can be compared bit for bit.
`propagate` does not replace it, and lists the calls the difference reaches.

## Add an adapter

1. Write an `Adapter` subclass (`adapters/base.py`) and decorate it with `@register`. `shapes(args)` gives the operand shapes, checked
   against the IR on the CPU. `prepare(torch, args)` builds the operands with the runner's functions and returns a `Launch`, whose `run`
   reads IR-bound tensors only from `inputs`.
2. For a compound op, set `slots` and override `check_call` and `prepare_call`, which receive all slots and the batch. Run one segment per
   slot, named after its kind.
3. List tensors the IR does not have in `supplies`, and differences from the simulator or vLLM in `notes`.
4. If the runner's launch code is still a closure, first extract it into a function or add a parameter in the runner. Do not rewrite it in
   the adapter.

Some ops are priced as an `elementwise` placeholder that moves the same number of bytes. To run the real operation instead:

- If the recording states its `math` (formula and constants), add it to `KERNEL_OF_MATH` in `ir.py`.
- If only the bytes are known, add it to the case's `substitutions`, with the source in `why`.
- If the real operation has no L1 kind, set `registered = False` on its adapter. Its isolated time is then empty.

An op with neither entry stays a `placeholder`. For GLM-5.3-Flash these are small index computations in `dsa.glue.*` and
`dsa.prefill_glue.*`, such as arange, mask comparisons, int32 casts and adding one.

## Limits

- One stream. A batch of at most 256 rows runs the shared experts on a side stream in MoE layers, so it is refused.
- The same batch on every rank, one token per decode request, and at most one prefill request.
- The row count must be a CUDA-graph capture size or above the largest one (2048), so that no padding is needed; `export` refuses others.
- A prefill chunk of 1 token is refused: it runs as decode, so use `requests`.

An unsupported program stops with an error.
