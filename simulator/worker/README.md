# L5 Worker — composition and cadence

L5 models one serving worker replica. A worker may own one GPU or a multi-GPU
parallel group. It turns L6 messages into model-cost queries, advances request
and KV state, emits typed events, and reports its next wakeup.

The canonical ownership, compatibility, and extension rules live in
`doc/detailed_design/L5.md`; this README is the production source-tree guide.

Deployments construct the composed types under `workers/` directly.
L6 still sees only `IterWorker` (plus the narrow AFD capabilities).

## Read the tree in this order

1. `iter_worker.rs` — the stable L6-facing protocol.
2. `shared/` — facts shared by components (`WorkerContext`, `AdvanceScope`).
3. `kv/` — resource ownership and request membership.
4. `admission/` — lifecycle and selection.
5. `execution/` — model input construction and cost evaluation.
6. `workers/` — cadence shells and one `build_*_worker.rs` recipe per concrete
   production worker.

The organizing equation is:

```text
Worker = <KV, Admission<Selection>, Execution> × Shell(cadence)
```

The three components are reusable axes. The shell is deliberately concrete:
whole-iteration, pull+decode, layer-slot pipeline, and FFN double buffer have
different timelines and should not be hidden behind one giant FSM abstraction.

## Production compositions

| Worker selector | KV | Admission | Execution | Shell |
|---|---|---|---|---|
| `whole_prompt` | `KvCacheStore`, one partition per attention-DP group | own flow: one `PendingOrder` queue; a prompt takes its partition when it starts, its session's if one holds its context, else round-robin | `UnifiedIterExecution` | `WholePromptWorker` |
| `chunked_prefill` | `KvCacheStore` with N partitions, optional host DRAM/SSD tiers per partition | own flow: per-rank `Deadline<PendingOrder>` queues, started prompts and reads | `UnifiedIterExecution` | `ChunkedPrefillWorker` |
| `speculative` | `KvCacheStore` with N partitions, optional host DRAM/SSD tiers per partition | own flow (`SpeculativeFlow`): per-rank queues, started prompts and reads, the verify and running caps | `SpeculativeIterExecution` | `SpeculativeWorker` |
| `speculative` as a `pd` decode pool (`build_pd_speculative_decode_worker`) | as `speculative` | the same flow, and `Handoffs` for the requests it takes over | `SpeculativeIterExecution` | `PdSpeculativeDecodeWorker` |
| `chunked_prefill` as a `pd` decode pool (`build_pd_decode_worker`) | as `chunked_prefill` | the same flow, and `Handoffs` for the requests it takes over | `UnifiedIterExecution` | `PdDecodeWorker` |
| `disagg_attn` | `KvCacheStore` | own flow: one `SessionStartOrder` queue, each request that fits KV gets a slot | `AttentionLayerExecution` | `SlotAttentionWorker` + private `AttentionSlotPipeline` |
| `disagg_ffn` | none | none; L6 sends complete tasks | `FfnTaskExecution` | `BufferedFfnWorker` |
| `pipeline_chunked_prefill`, stage 0 | `KvCacheStore`, one partition per attention-DP rank, sized by the most constrained stage's `KvCacheLayout`, optional host DRAM/SSD tiers; as a `pd` prefill pool, the held-KV ledger | `PipelineAdmission`: `PipelineLifecycle` (as a `pd` prefill pool, with a `PdHandoff` completion rule) and a `MicrobatchPlanner`, `PerRankQueues` or `SharedQueue` | `UnifiedIterExecution` | `PipelineHeadWorker` |
| `pipeline_chunked_prefill`, stages 1..N-1 | none | none; L6 hands over microbatches | `UnifiedIterExecution` | `PipelineStageWorker` |

Hybrid models (sliding-window, recurrent, or compressed state: Inkling,
Qwen3.6, GLM-5.3-Flash, DeepSeek-V4) use the same selectors and recipes; only
their `KvCacheLayout` differs.

## L6-facing surface

Every worker implements:

```rust
trait IterWorker {
    type Msg;
    type Event;

    fn id(&self) -> WorkerId;
    fn enqueue(&mut self, msg: Self::Msg);
    fn tick(&mut self, now: Time, events: &mut Vec<Self::Event>) -> Option<Time>;
    fn status(&self) -> WorkerStatus;
}
```

`tick` advances to a local fixpoint at `now` and returns the next useful
timestamp. `None` means quiescent. Events are pushed into the L6-owned sink and
carry their source worker id.

The AFD attention pool also needs `AfdAttnWorker::estimated_peak_kv`, for sticky
least-KV placement. The AFD FFN pool needs `IterWorker` alone.

Construction remains outside these traits. L6 passes family-local
`build_*_worker` recipes; it does not select KV/admission/execution components
itself.

## KV axis

`KvCacheStore` owns the resource lifecycle every worker uses:

```text
footprint → fits → reserve → commit_resident → advance → release
```

It is the only store (`kv/kv_cache_store.rs`). It is two types
that do not know each other: `ActiveKv` (`kv/active_kv.rs`), what requests hold
or have reserved, which says how much room it leaves; and `RetainedKv`
(`kv/retained_kv.rs`), finished sessions' context in HBM and the host tiers,
which keeps within the room it is given. Together they own:

- one private `ResidentPartitionState` per independent KV partition;
- the promised reservation ledger;
- the PD-prefill held-KV ledger;
- resolved request-prefill contexts and one retained-prefix cache per partition;
- worker-local retained-prefix partition lookup;
- sticky request→partition ownership;
- strict admission and KV sampling.

Workers, admissions and input builders call it directly; there is no trait in
front of it. A PD prefill (a pipeline head) moves a
finished prompt's context from running to held with `hold`, still counted in
capacity; `complete_handoff` releases it into the retained prefix (and, for a
tiered store, writes it as a finished round); `drop_handoff` frees it.

Iteration and slot input builders iterate over borrowed membership
(`prefill_admits`, `decode_members`), so the live batch is never cloned on the
hot path.

The implementation is split by ownership: requests' KV and the only strict
capacity gate live in `kv/active_kv.rs`, each partition's resident decodes in
`kv/shared/resident_partition.rs`; the host DRAM/SSD tiers, and the reads
from them, in `kv/shared/prefix_tiers.rs`, which knows nothing of HBM; `kv/retained_kv.rs`
moves contexts between HBM and them. Partition placement and the prefill
token gate belong to admission (`admission/placement.rs` and
`admission/token_budget.rs`).

Every charge is in KV units of the partition's `KvAccounting`
(`kv/shared/kv_accounting.rs`), resolved once at build from the model's
`KvCacheLayout`; the store never sees layout parts. One unit is the gcd of the
parts' entry bytes, so a layout of one per-token part counts plain tokens. The
accounting answers what a running request holds (`held_while_running`), what a
waiting one needs free (`needed_to_admit`), and what a retained prefix entry
keeps (`entry_charge`). `current_kv` stays context tokens for the model input;
charge never replaces it. The worker's flattened `KvAccountingSpec` picks
`kv_overhead` (`vllm` default: padding, state copies, engine blocks, in-flight
window tokens; `none`: model state only), `kv_part_padding` (one part's entry
bytes: `padded`, `unpadded` or a byte count, other rules unchanged),
`kv_block_tokens` (the engine block instead of the model's),
`prefix_resume_points`, `prefix_resume_interval`, and
`kv_max_in_flight_tokens`. Rules and rationale:
`doc/detailed_design/L5.md` §3.1–3.2.

`SessionInput` remains one closed immutable request declaration: `Standalone`;
`PinnedPrefix`, a standalone request whose trace declares its prefix resident on
arrival (resolved by every prefix-capable KV as a full hit on any partition,
reserved and released with the request, never retained or evicted); or a
session id plus its first trace arrival and declared reusable prefix. Admission asks
`KvCacheStore` to locate the best retained match before fallback placement, resolve
that partition's hit, gate the actual compute
`fresh + declared - resident`, and reserve the post-prefill context
`fresh + declared`.
An HP request waits when its retained owner is full; only a cold or evicted
session advances RR. Execution reads `ResolvedPrefillContext` from KV; request
progress records processed prefill work, not cache residency. At successful
admission, the resolved resident count is copied once to
`RequestTelemetry.prefix_cache_hit_tokens`; L7 writes that nullable observation
beside the immutable declaration in `request_slo` (`None` = never resolved,
`Some(0)` = resolved miss).

Retained prefix KV is evictable occupancy inside the same total attention
capacity as active, promised, and PD-held KV. `WorkerConfig::prefix_cache` is a
validated typed contract: `Opportunistic` uses all dynamically available slack
by default and may carry an optional retained-byte ceiling; `Disabled` is the
explicit no-reuse baseline. Active reservations shrink/evict retained entries
to preserve the physical capacity invariant. A hit transfers ownership out of
the cache until completion, so there is no inter-request sharing. PD prefill
returns held KV to the cache only after decode acknowledges the pull.

An entry resumes only at the `ResumePositions` its request left behind: any
length for per-token parts, but only where a sliding-window tail or recurrent
state was kept for the others (`prefix_resume_points`, default `prompt_end`
under `vllm`; `context_end` keeps the state at the unfloored context end, so a
hit is the whole context or nothing; with it, `recurrent_state_checkpoints: k`
on the chunked selectors keeps the latest `k` round-end states per entry, one
unit with the context, and `recurrent_state_anchors` the latest hand-back and
pass ends plus strided earlier pass ends, `kv/shared/state_retention.rs`). A hit is the largest position at or below the declared prefix.
A running request's tails and states at positions it has already passed are
live checkpoints: like retained entries they are a soft, evictable tier that
never enters `fits` or `kv_usage`, and they win the slack over retained
entries. The implementation lives in `kv/shared/prefix_cache.rs`;
`kv/active_kv.rs` owns the ledger and the capacity gate.

The same combined accounting feeds `kv_snapshot`, in KV units: `active_kv`
remains total committed attention KV (live checkpoints included), while `retained_prefix_kv` exposes its retained-cache
component. The sampler keeps both values from the same throttle-window peak
submit, so their difference is a valid non-prefix occupancy rather than a
difference between unrelated maxima.

Every prefix-capable KV worker also owns one sparse `PrefixCacheLogger`. It
writes `prefix_cache_event` from mutation receipts returned by
`kv/shared/prefix_cache.rs`: admission-time ownership transfer (`activate`), exact
victim removal and reason (`evict`), and completion/PD-ack return (`retain`). A
worker-local sequence orders equal-time mutations, and entry/cache before/after
counts make the stream replayable. An `activate` row's `full_hit_tokens` is the
hit the entry would give if every position were resumable. The logger is an
observer of the same `KvCacheStore`; it does not infer operations from `kv_snapshot` or maintain shadow
residency.

The pipeline head may put host tiers behind its prefix cache, and
`chunked_prefill` behind each attention DP rank's (any model; per-rank bytes are
the rank's layout over its attention shards, `TierBytes::per_gpu`)
(`PrefixTierSpec`: `dram_tier_*`, `ssd_tier_*`, `prefix_tier_*`). A
`chunked_prefill` model whose `prefix_redistribution` is not `None` stores KV its
ranks replicate once per partition (`TierBytes::of_layout_once`), each rank
reading an equal share over its own link, and prices the redistribution with
the request's first chunk. That needs shared host memory plus an all-gather (or
broadcast); support in vLLM is not verified. Each
partition's `TierChain` (`kv/shared/tier_chain.rs`) keeps one entry per session
per tier in tier tokens (one GPU's per-token bytes, `TierBytes`; a pipeline's
folds the stages' layouts, `TierBytes::of_pipeline`), written through or as the victim
tier of the one above, evicted by its own policy, and cut at admission when a victim entry
outgrows what the request shares. `KvCacheStore` plans, starts, lands and
restores reads (`kv/shared/tier_reads.rs`): a read holds its request's whole
footprint on HBM until its landed context is put back just before admission.
With `prefix_tier_loading_area` > 0 reads are staged: a loading area of
`floor(capacity x fraction)` units stays held on HBM (and a DRAM area carved
from DRAM when SSD is behind it); a staged read holds only what it lands, starts
when it fits its area or the area is empty, and an SSD read lands in DRAM before
it hops on to HBM on DRAM's channel. A read
moves the states that survive the round as an HBM take carries them: the states
a round adds (`1 + external_decode`) are set once, by
`KvCacheStore::with_external_decode` on each prefix cache, and the tier chains
take that value. `TierStateOptions` sets the rest of how tiers move states:
`tier_state_compression_ratio` (stored size in tiers and on SSD,
decoded on DRAM's channel and in HBM's area),
`recurrent_state_anchors_in_place`, and `prefix_tier_keep_prefix_copies` (a
PD write-back landing keeps the session's shorter tier copies, so a victim
tier writes only what its copy lacks). With `external_decode` the store's
`release_handing_back` / `hand_back_context` split a request's release from its
decode's hand-back, which extends the prompt's HBM context and writes the
round through. Under late binding a stage's ranks share their tiers' space
(`kv/shared/stage_tier_space.rs`): one
clock per tier across the ranks, and what a rank's last tier evicts moves to
the sibling with the most room, older entries there leaving first when that
makes it fit and none leaving when it does not; a
session's context moves between partitions at no cost
(`KvCacheStore::migrate_session`, rows with reason `migrated`). A lone chain keeps its own
clock. Tier entry changes are `prefix_cache_event` rows with `tier` set; the tiers'
counters become the pool's `tiers` in `raw/kv_cache.json`, written when the
store is dropped and rewritten after the run. Rules:
`doc/detailed_design/L5.md` §3.3.

## Admission axis

Admission owns lifecycle gates, not pending membership, KV arithmetic, or model
input. A `PendingOrderPolicy` owns the pending set and exposes one stable head
through `peek`/`pop`.

`WholePromptWorker`, `ChunkedPrefillWorker` and
`SlotAttentionWorker` compose no admission or shell: each file is a whole flow, from a request's arrival to its
release. They call the same functions (`admission/request_steps.rs`, `placement.rs`, `bounded_future.rs`,
`fresh_reads.rs`) on the same `KvCacheStore`.

The speculative workers are whole flows too, in one file
(`workers/iter/speculative_worker.rs`). `SpeculativeFlow` forms, runs and
settles an iteration; `SpeculativeWorker` and `PdSpeculativeDecodeWorker` each
write their own `tick` around it, so a colocated worker and a PD decode pool
decode alike. The PD worker also holds `Handoffs` (`admission/handoffs.rs`). A
`PdDecodeMsg::Handoff` is placed on a rank as a new request is (`dp_placement`)
when it arrives, waits in that rank's FIFO until its whole footprint fits,
reserves it (`KvCacheStore::reserve`), and pulls its context into that rank's own receive comm group. At the
first formation at or after the pull lands it is committed resident, enters
decode with the prefill's first token already emitted, and
`PdDecodeEvent::PullComplete` lets the prefill release its KV.

`admission/decode_completion.rs` holds how far one resident decode moves per
iteration: one token (`advance_one_token`), or a speculative verify.
`SpeculativeDecodeCompletion` submits a `draft_tokens + 1` verify window per
resident request (clipped at `max_model_len`, below) and retires the target's
own token plus the leading run of accepted drafts, so its requests advance by
different distances in the same iteration. Membership, capacity, and batch
composition stay with the lifecycle; the query width it publishes is what sizes
the mixed-iteration token budget and what the execution adapter lowers into the
L4 input.

`SpeculativeDecodeCompletion`'s acceptance draw is keyed by `(seed, request, tokens already emitted, draft
position)` rather than drawn from one stream, so a request accepts the same
chain no matter which requests it was batched with. Comparing two schedulers on
one trace therefore measures the schedulers, not a reshuffled random stream.

The lifecycle freezes `AdmissionCandidate` facts once at enqueue. Its
`conversation_start_time` is a session's first trace-declared arrival, or the
standalone request's own release. Production builders choose `SessionStartOrder`,
which ranks that key oldest-first and uses the per-admission monotonic enqueue
sequence for ties. `FifoOrder` and `ShortestJobFirst` remain available as
explicit composition seams.
Queues that represent active cadence state—PD pull/decode timelines, AFD slot
work, and FFN tasks—remain in their shells and are not selection policies.

The AFD FFN family has no admission component because L6 already gives it a
complete `FfnTask`.

## Execution axis

Execution owns the model, reusable input buffer shape, and `CostBuffers`:

- `UnifiedIterExecution` builds one `UnifiedArchInput` group per KV partition.
  Multi-partition workers also retain the exact per-partition token vector for
  ragged EP communication; the execution adapter derives it from those same
  groups without changing placement.
- `SpeculativeIterExecution` is its sibling for a model that implements
  `SpeculativeUnifiedModel` instead of `IterwiseUnifiedModel`. It builds a
  `SpeculativeArchInput`, whose decode side carries a `(kv_len, query_len)` pair
  per request rather than one KV length: a verify pass submits `draft_tokens + 1`
  rows per resident decode, so `decode_tokens` counts query rows and request
  cardinality is no longer recoverable from it. The width is a worker-lifetime
  constant because it selects a profiled kernel shape; how far a request actually
  advances after the verify belongs to the lifecycle's `SpeculativeDecodeCompletion`, not
  here.
  At the context limit the width follows vLLM's scheduler: a request with
  `resident` keys verifies `min(draft_tokens + 1, max_model_len - resident - 1)`
  rows (`SpeculativeDecodeInput::verify_query_len`), so the position it samples
  stays inside `max_model_len`. Its `kv_len` and `query_len` shrink together,
  keeping necessary-work conservation, and `SpeculativeDecodeCompletion` retires no more
  tokens than those rows. Models whose decode kernels take one uniform
  width price that rare ragged row on their prefill (varlen) path, which is
  also how vLLM leaves the uniform-decode graph. The mixed-iteration token
  budget still reserves the full width for it.
- `AttentionLayerExecution` builds one slot's `AttnArchInput` and costs
  one attention layer.
- `FfnTaskExecution` splits token counts across FFN DP groups and
  costs Bootstrap/Bridge/Terminal sections.

Transfer submission stays in the shell
because it is part of cadence overlap, not model math.

## Production cadence families

### 1. Whole iteration: `workers/iter/`

Every worker here runs

```text
settle the batch that ended → form the next → run it → repeat
```

and writes that loop itself. They share functions, not an interface, so a change
to one worker's order cannot reach another's.

### 2. PD decode: `admission/handoffs.rs`

`PdDecodeWorker` and `PdSpeculativeDecodeWorker` are a whole-iteration worker
with `Handoffs` beside it: the hand-offs that wait for a rank and the KV pulls
in flight. Pulls start and land at step boundaries.

A request enters the decode partition only after its prompt KV lands. Pull
completion acks the exact prefill worker that still holds the source capacity.
The prefill's first token reaches the client only at this takeover, through
the decode (vLLM's disaggregated proxy discards the prefill's output; SGLang's
decode streams the token the prefill handed over), so its time moves there
(`record_decode_takeover`): TTFT includes the prefill-to-decode gap, TPOT does
not, and the prefill end stays in the stage log as the start of
`pending:kv_pull`.

### 3. Layer-slot attention: `workers/afd_attention/`

`SlotAttentionWorker` combines fresh-request admission with a private
three-slot pipeline. Each slot walks:

```text
Wait → WaitComplete → Pull → PullComplete → Compute → AwaitFlush
```

At most one slot pulls and one computes. `AwaitFlush` is released by L6's
all-worker layer barrier, keeping empty shards in lockstep. The KV partition is
shared across slots; slot identity is cadence, not a KV partition.

### 4. Buffered FFN: `workers/afd_ffn/`

`BufferedFfnWorker` has no KV/admission axes. It overlaps one incoming gather
with one current section compute:

```text
incoming → pulling_task → computing_task → SectionReady / IterComplete
```

Terminal owns token emission and completion but preserves the sticky attention
worker as the request's recorded location.

### 5. Pipeline stages: `workers/pipeline/`

A pipeline-parallel replica is one head and `depth - 1` followers, each on its
stage model's `gpus_per_replica` GPUs. A stage with several attention-DP ranks
(`num_attn_dp_groups`) gets one KV partition, queue and microbatch budget per
rank in the head, each spread over the rank's `num_attn_shards` GPUs.
Requests go to a rank at arrival (`dp_placement`), or, with
`dp_placement: late-binding` (not vLLM, `admission/pipeline/shared_queue.rs`), wait in
one shared queue whose requests each formation offers to the ranks whose fill
reaches them (`WorkAhead`), the session's home rank first, a host-tier read
starting after the fill on the least-loaded rank; `dp_even_rank_split` then
cuts every rank's prefill to the least work a rank with work holds, floored at
`min_microbatch_tokens`. Late binding takes the PD hand-off (held per rank) and
the write-back (landing on the rank that has the session by then), but
rejects the early hand-off, kept prefix copies, staged loading, a prefill rank, hits-first, balanced retention and back batching
(`deployment::pp::validate_late_binding`).
`PipelineHeadWorker` owns admission and KV for the whole pipeline and stage 0's
compute. It forms a microbatch whenever stage 0 is idle and fewer than `depth`
microbatches are in flight, and starts it at the exact time that became true
(stage 0's finish, an exit, or the tick a request arrived on), not on the tick
grid:

```text
form_microbatch → build input → commit_microbatch → stage-0 compute
  → MicrobatchLaunched … MicrobatchExit → complete_microbatch
```

Admission is two parts (`admission/pipeline/`). `PipelineLifecycle` keeps the
books: requests in flight, tickets, completion, PD, reads and copies. A
`MicrobatchPlanner` holds the waiting and started prompts and forms each
microbatch: `PerRankQueues` (vLLM) or `SharedQueue` (late binding), chosen when
the head is built. Another way of scheduling is another planner file.

The lifecycle commits a chunk's prefill progress when it is
scheduled (vLLM V1), so the next microbatch can carry the same prompt's next
chunk while the previous one is on a later stage. Token emission, decode KV
advance, `Done`, and KV release wait for the exit, stamped with the exact exit
time. A decode step needs the previous token, so a running request has at most
one microbatch in flight; each microbatch takes the ready decodes first, then
started and fresh prompts, under one token budget whose prefill share follows
the head's `MicrobatchBudget` (the round counts in-flight prefill too). Ready
decodes all join by default (vLLM); `balance_decode_microbatches` caps them at
`ceil(resident decodes / depth)` per microbatch. Admission writes the chosen
decode subset into `IterBatchPlan`, and input lowering skips the resident decodes
outside it.

`PipelineStageWorker` has no KV/admission axes. It runs microbatches FIFO,
double-buffering one activation pull against one compute, at exact times derived
from the previous stage's `ready_at`. It stamps no request stage, so requests stay
located on their head.

## Transfers between workers

`gpu_cluster.rs` prices and times every byte that moves between workers: PD
pulls and write-backs, AFD gathers, pipeline activations. (Host-tier reads and
writes do not: each tier has its own FIFO channel, `kv/shared/tier_chain.rs`.)

**What it stands for.** Every transfer is posted at once, and the network shares
each link equally between the transfers on it. That is how vLLM's NIXL connector
posts KV reads: one non-blocking transfer per request, with no order or
reservation between requests. Concretely (`gpu_cluster/flow_engine.rs`):

- A port is one direction of a comm group's links on one hop (NVLink or NIC).
- A transfer, gather or scatter is one flow with one speed. Speeds are the
  max-min fair allocation over the ports, recomputed when a flow starts or its
  last byte leaves. Nothing is tuned.
- Alone, a flow takes the measured `p2p` time to the nanosecond. That time is
  split at the curve's latency (its extrapolation to 0 bytes): the rest is link
  time and is shared; the latency follows it and occupies no link.
- `submit_*` returns a `TransferId`. A worker polls `landed(id, now)` and sleeps
  until `earliest_landing(id)`, a lower bound, because the landing moves as other
  transfers start and end.
- A `gpu_cluster` row covers submission to landing. `solo_ms` is the time on
  idle links, so `net_end_ms - net_start_ms - solo_ms` is what sharing cost.

**Equal sharing is an assumption.** The engines' sources show that transfers are
posted together, not how NICs and switches divide a link between them. It has
not been measured; a many-to-one RDMA test would.

**Not modeled:** congestion control and its losses, switch oversubscription, two
rails per operation (NIXL sets UCX `MAX_RMA_RAILS=2`; it matters with more than
one NIC per GPU), and the limit of Mooncake's pull connector (10 transfers at a
time per worker by default).

## Construction and deployment wiring

Every concrete recipe is isolated in a `build_*_worker.rs` file. Repeated
allocation/capacity/sampler/cost setup lives in a family-neutral or
family-private essentials helper, while the recipe visibly selects its concrete
KV, admission, execution, and shell. The whole-iteration helper
(`workers/iter_build_essentials.rs`) takes plain model facts — GPUs per replica,
the resolved `KvAccounting`, partition count, cost manifest — instead of a model
handle, so it names no L4 model trait and cannot select an execution adapter. It
returns the `CostBuffers`; the recipe wraps them. The same file holds the KV
helpers every KV-owning recipe shares: `resolve_kv_accounting` (layout, attention
shard count and worker options to `KvAccounting`), `kv_cache_store`,
`with_host_tiers` (the config's host tiers and loading area; it rejects a
loading area on a layout whose tiers store no recurrent state), and
`prefill_chunk_end_quantum`. The pipeline head resolves the most constrained
stage's layout (`pipeline_kv_cache_layout`).

Deployments and pool controllers only call those recipes:

- unified → `build_whole_prompt_worker` /
  `build_chunked_prefill_worker` / `build_speculative_worker`
- PD prefill → `build_pipeline_head_worker` / `build_pipeline_stage_worker`
  with `pd_handoff` set
- PD decode → `build_pd_decode_worker` / `build_pd_speculative_decode_worker`
- AFD attention → `build_afd_attention_worker`
- AFD FFN → `build_afd_ffn_worker`
- PP → `build_pipeline_head_worker` / `build_pipeline_stage_worker`

Message/event enums, pool behavior, and flow barriers remain L6 contracts; the
composition refactor does not create a second deployment layer.

`chunked_prefill` is a generic whole-iteration recipe, not a model-specific
scheduler. It uses the ordinary pending-order and partition-placement
contracts and exposes prompt chunks bounded by `max_batch_tokens`. Its
shell-owned iteration plan expresses whether resident decode shares that
iteration (`mix`) or waits behind a runnable prefill
(`separate-prefill-priority`); KV membership is unchanged in both cases. It
does not replay an observed DP rank or rewrite request shapes. An optional
chunk-end alignment (`with_chunk_end_alignment`) ports vLLM's Mamba `align`
split: non-final chunks end on recurrent-state checkpoint boundaries, and the
budget a clipped chunk leaves may start further prompts.
`prefill_chunk_end_quantum` sets its block to the layout's engine block when
the layout keeps a resumable per-request state, prefix caching is on, and
`prefill_chunk_alignment` resolves to `checkpoint`; unset follows
`kv_overhead` (`vllm` aligns, `none` does not), and `plain` gives
`min(remaining, budget)` chunks. The `speculative` recipe applies the same
block; when its model's drafter prunes the last matching prefix block
(`SpeculativeUnifiedModel::prunes_last_prefix_block`, vLLM's
`use_eagle_block_drop` for MTP/EAGLE/DFlash), the prompt's last checkpoint, and
therefore the stop no chunk may run past, sits one block earlier. Only that
chunk-end stop reads the hook; prefix-hit lengths do not yet drop the block.

The `chunked_prefill` and `speculative` workers choose when to admit prefill
with `prefill_schedule_mode` and a positive `prefill_schedule_interval` N.

- `periodic` (default) permits prefill on steps 0, N, 2N, and so on. N defaults
  to 1. A rank can admit sooner if it has no decode or its previous attempt
  left new requests queued. Retraction alone does not grant another attempt.
  A single engine counts executed batches over its lifetime. A DP worker starts
  again at zero after all ranks drain, including reads and PD handoffs.
- `after-prefill` reserves the next N steps for decode each time a batch
  computes prefill, including continuation chunks. For N = 2, a prefill on
  step 0 normally permits the next prefill on step 3. A backlog does not
  shorten the interval. Attention DP ranks synchronize on each prefill
  batch. Each rank clears its countdown when its local number of decodes is
  below `prefill_schedule_min_decodes` (default 0). If no rank can decode,
  prefill can proceed immediately. The simulator omits DP dummy steps.

Either rule can run with either `batch_policy`. On a deferred step, host-tier
reads can start but local prefill computation waits, including the next chunk
of a started prompt. The simulator also defers a fresh prompt with one token
left to compute. vLLM can run that token on a deferred step.

For `pending_order: shortest-prefill-first`, a nonnegative
`pending_order_aging` (default 0) lets earlier arrivals gain priority.
Each rank counts the prefill tokens it actually schedules. Each request's
stable key is its prefill work plus the integer part of the aging factor
times the counter at enqueue. With a factor of 0.5, serving 10 tokens
while a request waits gives it a five-token advantage over a new arrival.
This linear rule is an experiment independent of the scheduling interval.

Both chunked lifecycles (`chunked_prefill` per attention DP rank, and the
pipeline head) take the same scheduling options, all off by default (vLLM):

- `pending_order` picks the fresh-request policy; `shortest-prefill-first`
  (`ShortestJobFirst::by(JobSize::PrefillTokens)`) orders by the prefill a
  request still needs, its fresh tokens plus any declared prefix not resident.
- `srpt` sets `StartedOrder::ShortestRemaining` (`admission/started_order.rs`):
  queued prompts no longer than a started one go before its next chunk.
- `MicrobatchBudgetSpec` (`microbatch_split`, `min_microbatch_tokens`,
  `long_prefill_token_threshold`, `load_budget_*`) resolves to one
  `MicrobatchBudget` (`admission/microbatch_budget.rs`). The lifecycle counts
  the backlog it follows (a DP rank's queued and started prompts; the head adds
  its in-flight prefill); `even` is pipeline-only.
- `ForceScheduleSpec` (`force_schedule_after_ms`) wraps the policy in
  `Deadline<P>` (`admission/policy/deadline.rs`), which serves a request that has waited
  past the bound before the rest of its queue; `promote(now, held)` runs at the
  start of each formation. `force_schedule_hits_first` (with the bound and
  `srpt`) splits the overdue requests by cost class (`HitsFirst`): those whose
  context HBM or a tier holds go first, and the srpt fill runs once per class
  (`fill_steps`). `force_schedule_hits_first_when_at_risk`
  splits only while the pipeline head (or a `chunked_prefill` rank) finds a
  queued request's tier context at risk from the overdue misses' compute tokens
  (`KvCacheStore::tier_sessions_at_risk`); without tiers it never splits.

On the pipeline head and on each `chunked_prefill` or `speculative` rank with host tiers (one
shared lifecycle, `FreshReads` in `admission/fresh_reads.rs`), a fresh request whose context a tier
holds beyond HBM goes pending -> reading -> landed -> started; landed requests
are offered first. `prefix_tier_max_read_wait_ms` with
`prefix_tier_read_wait_policy` (`ReadWait`, `admission/read_wait.rs`) passes
over or stops at a request whose read would wait too long for its channel. The
worker wakes at each landing (`KvCacheStore::next_tier_landing`; when every
queued request is reading, only then). A
`chunked_prefill` rank with tiers or `external_decode` keeps sessions sticky:
the rank retaining the session in HBM, else the session's last rank, else load. With
staged loading, `start_staged_reads` runs at the start of each fresh pass
(overdue requests, then the pending order) and starts reads in order until
both loading areas are out of room; once HBM's is, only SSD reads can still
start, so the rest of the pass walks the queues in place
(`Deadline::visit_all_in_order`) and plans only requests whose tier hit can
land in DRAM (`KvCacheStore::may_plan_dram_read`). Admission passes over a
request until its read lands. The areas and their arithmetic stay in the KV store. With
`external_decode` either lifecycle owns an `ExternalDecode` completion rule
(`admission/external_decode.rs`): a request runs to its first token, and its
context is handed back after every release of the microbatch.

As the prefill pool of a `pd` deployment (`WorkerConfig::pd_handoff`, from
`pd_release`) the pipeline head owns a `PdHandoff` rule instead
(`admission/pd_handoff.rs`), the sibling whose decode runs in the simulation: a
request whose prompt leaves the last stage with its first token and has outputs
left is held (`KvCacheStore::hold`, still counted in capacity) and emitted as
`PipelineHeadEvent::PrefillDone` with its context tokens and each stage's
slice of them (`StageHandoffBytes`, `kv/shared/handoff_bytes.rs`: every stage
layout's one-copy model bytes at the context). The decode rank gathers the
slices into its receive group (`GpuCluster::submit_kv_pull`,
`KvSource`); its `PullComplete` returns as `PipelineHeadMsg::ReleaseKv`,
which `pd_release: retain` (default) turns into the session's retained prefix
and `drop` frees. The stages carry `PdStage`. A one-output request completes
at the head. With `writeback_target: sticky-prefill` (`pd_writeback`) the
decode holds each finished session round's whole context (prompt plus every
output but the last) until the head that prefilled it takes it back into its
DRAM tier: the `Writeback` starts at once (it holds nothing on the head), the
decode rank scatters each stage its slice (`submit_kv_writeback`, kind
`pd_kv_writeback`), and at the landing the round becomes DRAM's entry for the
session and supersedes every shorter copy (HBM and each tier,
`kv/retained_kv/writeback.rs`). The head's `WritebackLanded` frees the
decode's hold.

With several attention partitions (an attention-DP arch), `dp_placement`
chooses where a cold request lands. `round-robin` (default) rotates blindly;
`vllm-least-loaded` ports vLLM's DP load balancer
(`DPLBAsyncMPClient.get_core_engine_for_request`): lowest `waiting + running`,
waiting requests penalised by `6 * max(0, kv_usage - 0.5)` each, scan start
rotated per placement. Retained-prefix affinity still wins over both.

KV admission is a separate selector component (`kv_admission_policy`), shared
by `chunked_prefill` and `speculative`:

- `full-footprint` (default) reserves the complete request KV footprint once
  and never retracts.
- `bounded-future` admits against a near-future estimate. It then checks
  every decode step's physical allocation, sized at `min(step, remaining
  output)` per request, where the step is the verify width under speculation.
  On a shortfall it retracts a decode for recompute. A `mix` engine claims that
  step before admitting and admits nothing in a step that retracted, as vLLM
  does; a `separate-prefill-priority` engine checks only on its decode-only
  steps, as SGLang does.
- `decode_retraction_policy` selects the victim. `length` (SGLang) takes the
  fewest emitted tokens and requeues behind waiting requests. `fcfs` (vLLM)
  takes the most recently admitted request and requeues it at the head.
