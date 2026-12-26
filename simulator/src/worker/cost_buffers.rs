//! `CostBuffers` — the eval / cost-log scratch + writer bundle that every
//! cost-logging worker carries. A worker would otherwise hold the writer plus
//! a few reusable buffers and repeat, at every eval site, the ~25-line block
//! that refills the input log, builds the cost-log row, and writes it. Folding
//! that into one struct keeps the worker files focused on FSM / role logic and
//! gives `cost_log` a single point of edit when its schema or call shape changes.
//!
//! Two entry points over the same buffers + writer:
//!   * [`run_section`](CostBuffers::run_section) — the general one. Evaluate one
//!     building block (handed the reused buffers + an optional capture sink via a
//!     closure, so it threads the heterogeneous attn/ffn signatures), then write
//!     one row tagged `section` / `layer` / `batch_id`. The AFD layer-wise workers
//!     call this once per section per layer.
//!   * [`run_iter`](CostBuffers::run_iter) — a convenience for the iter-wise
//!     workers, whose whole iteration is one fused `eval_iter`. It is `run_section`
//!     specialized to `section = "iter"`, `layer = -1`, `batch_id = 0`.
//!
//! Per-leaf `slot_input` capture (via the model's `*_with_inputs` methods) is part
//! of the row contract, so it runs only when a logger is attached — we don't pay
//! the per-leaf clone when no row will be written.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::path::PathBuf;

use crate::arch::contract::{
    ArchGroupInput, IterwiseUnifiedModel, SpeculativeArchGroupInput, SpeculativeArchInput,
    SpeculativeUnifiedModel, UnifiedArchInput,
};
use crate::common::{Time, WorkerId};
use crate::log::{
    remove_stale_cost_artifacts, CostLogEntry, CostLogPolicy, CostLogger, GroupInputLog,
};
use crate::timing::{CostManifestDoc, CoverageFlags, LeafMetrics, SlotInput};

/// Upper bound on distinct cached section results per worker. AFD attn keys churn
/// as KV grows (~a few new keys per iteration), so the table is cleared wholesale
/// once it exceeds this — cheap and rare, and a dropped entry merely recomputes.
/// Sized generously so the ffn side's distinct `tokens_per_group` shapes rarely
/// overflow; each entry is tiny when logging is off (just the `agg`).
const COST_CACHE_CAP: usize = 1024;

/// A memoized section result — everything a cache hit needs to reproduce the miss
/// path exactly: the returned aggregate plus, when a logger is attached, the
/// per-slot breakdown and captured inputs for an identical `cost_log` row. With no
/// logger the slot vecs stay empty (a hit emits no row), so the sim-speed path pays
/// no per-entry allocation.
struct SectionSnapshot {
    agg: LeafMetrics,
    slots: Vec<LeafMetrics>,
    slot_inputs: Vec<SlotInput>,
}

/// FNV-1a over the whole key byte stream — a *combining* hash. Unlike
/// [`IdHasher`](crate::common::id::IdHasher), which keeps only the last integer
/// written (a single Fibonacci multiply) and so is unsuitable for a multi-`u32`
/// slice key, this folds every byte. Correctness never depends on the hash — the
/// `Box<[u32]>` key is compared exactly — this only spreads buckets.
struct FlatHasher(u64);

impl Default for FlatHasher {
    fn default() -> Self {
        Self(0xcbf2_9ce4_8422_2325) // FNV-1a 64-bit offset basis
    }
}

impl Hasher for FlatHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        // The default `write_u32`/`write_usize` (used when hashing the `[u32]` key +
        // its length prefix) route through here, so folding bytes covers the whole key.
        let mut h = self.0;
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3); // FNV-1a 64-bit prime
        }
        self.0 = h;
    }
}

/// Per-worker eval / cost-log scratch state + writer. Drop one of these into a
/// worker struct in place of a `cost_logger` + the reusable eval buffers, and
/// call [`run_section`](Self::run_section) (layer-wise) or [`run_iter`](Self::run_iter)
/// (iter-wise) where the worker computes a block's cost.
///
/// Opened with a [`CostManifestDoc`] of named sections, so each row's `section`
/// field selects which sub-manifest names its slots. The iter-wise path uses a
/// degenerate single-`iter` manifest (see [`new_iter`](Self::new_iter)); the AFD
/// layer-wise path uses the model's multi-section manifest. `CostLogger` itself
/// stays model-agnostic.
pub struct CostBuffers {
    /// Reused per-slot eval output buffer (filled by the model's eval method).
    slots: Vec<LeafMetrics>,
    /// Reused CostTree-aggregation scratch (contents not meaningful on return).
    scratch: Vec<LeafMetrics>,
    /// Reused per-leaf input capture buffer. Filled only on the `*_with_inputs`
    /// path (active when a logger is attached); otherwise stays untouched.
    slot_inputs: Vec<SlotInput>,
    /// Reused per-group input log scratch — refilled in place per row before
    /// `logger.record`.
    groups: Vec<GroupInputLog>,
    worker_id: WorkerId,
    /// `Some` when cost-log writing is active for this worker. A failure to open
    /// the writer at construction degrades to `None` (with a warn) so the sim
    /// still runs.
    logger: Option<CostLogger>,
    /// Which iterations write a row while `logger` is attached.
    policy: CostLogPolicy,
    /// Content-addressed cache of per-section eval results, keyed by the packed
    /// section name + the arch input's [`cost_signature`](GroupLogSource::cost_signature).
    /// AFD is layer-homogeneous (every layer re-evaluates the same section on the
    /// same batch), so all but the first layer of an iteration hit. Bounded by
    /// [`COST_CACHE_CAP`]; the exact `Box<[u32]>` key makes a hit bit-identical to a
    /// fresh eval.
    cache: HashMap<Box<[u32]>, SectionSnapshot, BuildHasherDefault<FlatHasher>>,
    /// Reused key buffer so a cache lookup allocates nothing on a hit.
    key_scratch: Vec<u32>,
    /// GPU wall / kernel time multiplier (≥ 1.0): every segment's returned wall
    /// Time is `kernel_time * gpu_time_multiplier` (inter-kernel overhead). From
    /// the worker's [`WorkerConfig`]; 1.0 = no overhead (predict passes 1.0).
    gpu_time_multiplier: f64,
    /// Multiplier [`run_iter`](Self::run_iter) applies instead when the batch
    /// schedules any prefill tokens. Equals `gpu_time_multiplier` unless set by
    /// [`with_prefill_gpu_time_multiplier`](Self::with_prefill_gpu_time_multiplier).
    prefill_gpu_time_multiplier: f64,
    /// Slot names, kinds and configs per section, to name a slot no kernel
    /// covers ([`uncovered_slots_message`]).
    manifest: CostManifestDoc,
}

impl CostBuffers {
    /// Build the buffer set, opening the cost-log writer if a `log_dir` was
    /// configured and `policy` writes one. An open failure logs a warning and
    /// disables logging — never aborts the sim. `policy` picks which iterations
    /// write rows; it never changes the returned times. `pool_tag` names the writer stream (e.g. PD's `prefill` /
    /// `decode`, AFD's `attn` / `ffn`, the offline `predict`); the per-row
    /// `section` field — not `pool_tag` — distinguishes building blocks.
    pub fn new(
        log_dir: Option<PathBuf>,
        policy: CostLogPolicy,
        pool_tag: &'static str,
        worker_id: WorkerId,
        manifest: &CostManifestDoc,
        gpu_time_multiplier: f64,
    ) -> Self {
        if let Some(dir) = log_dir.as_deref().filter(|_| !policy.writes()) {
            if let Err(e) = remove_stale_cost_artifacts(dir, pool_tag, worker_id) {
                tracing::warn!("cost_log off: failed to remove an earlier run's files: {e}");
            }
        }
        let logger = match log_dir.filter(|_| policy.writes()) {
            Some(dir) => match CostLogger::open(&dir, pool_tag, worker_id, manifest) {
                Ok(logger) => Some(logger),
                Err(e) => {
                    tracing::warn!("cost_log disabled: failed to open writer: {e}");
                    None
                }
            },
            None => None,
        };
        Self {
            slots: Vec::new(),
            scratch: Vec::new(),
            slot_inputs: Vec::new(),
            groups: Vec::new(),
            worker_id,
            logger,
            policy,
            cache: HashMap::default(),
            key_scratch: Vec::new(),
            gpu_time_multiplier,
            prefill_gpu_time_multiplier: gpu_time_multiplier,
            manifest: manifest.clone(),
        }
    }

    /// Scale prefill-bearing iterations by `multiplier` instead of
    /// `gpu_time_multiplier`; `None` keeps the single multiplier. Only
    /// [`run_iter`](Self::run_iter) distinguishes the stages.
    pub fn with_prefill_gpu_time_multiplier(mut self, multiplier: Option<f64>) -> Self {
        if let Some(multiplier) = multiplier {
            self.prefill_gpu_time_multiplier = multiplier;
        }
        self
    }

    /// Iter-wise convenience constructor: the model exposes one fused CostTree, so
    /// its manifest is a single `iter` section. Equivalent to [`new`](Self::new)
    /// with `CostManifestDoc::single("iter", model.cost_log_manifest())`.
    pub fn new_iter<M: IterwiseUnifiedModel + ?Sized>(
        log_dir: Option<PathBuf>,
        policy: CostLogPolicy,
        pool_tag: &'static str,
        worker_id: WorkerId,
        model: &M,
        gpu_time_multiplier: f64,
    ) -> Self {
        Self::new(
            log_dir,
            policy,
            pool_tag,
            worker_id,
            &CostManifestDoc::single("iter", model.cost_log_manifest()),
            gpu_time_multiplier,
        )
    }

    /// Run one building block's eval through `eval` and (if logging) write its
    /// `cost_log` row, returning the segment's **wall `Time`** = kernel-folded time
    /// × this worker's `gpu_time_multiplier` (inter-kernel overhead). The `cost_log`
    /// row it writes stays PRE-scale (pure kernel time); only the returned Time
    /// carries the overhead, so the overhead surfaces as a gap between iter/section
    /// slices in the trace, never inside a kernel slice. `eval` is handed the reused
    /// `slots` + `scratch` buffers
    /// and an optional capture sink: `Some(inputs)` when a logger is attached (call
    /// the model's `*_with_inputs` method), `None` otherwise (call the plain `*_cost`
    /// method). `section` names the block (`attn` / `prologue` / `pre_attn` /
    /// `post_attn` / `post_attn_last` / `epilogue` / `iter`), `layer` the layer index
    /// (`-1` for iteration-level prologue/epilogue/iter), `batch_id` the AFD slot,
    /// and `groups` the per-shard input context (logged as the row's `input_section`)
    /// — the attn/iter sides pass `[ArchGroupInput]`, the ffn side bare `[u32]` token
    /// counts, both via [`GroupLogSource`].
    ///
    /// `cache_key` opts this call into result memoization: `Some(k)` caches the section
    /// result under `(section, k)`, returning it on a repeat without re-running `eval`.
    /// `k` must be a *small* identity that changes iff the cost input does — the caller
    /// keeps it cheap: attn passes its `(iter_id, slot)` identity (its real input,
    /// `decode_kv_lens`, is O(batch) and costlier to hash than the eval it would save,
    /// and it never repeats across iterations anyway); ffn passes its small
    /// `tokens_per_group` (which *does* recur across randomly-assigned tasks). `None`
    /// disables caching (iter-wise callers eval once per iteration — nothing repeats).
    pub fn run_section<G, F>(
        &mut self,
        section: &'static str,
        layer: i16,
        iter_id: u64,
        batch_id: u64,
        groups: &G,
        cache_key: Option<&[u32]>,
        now: Time,
        eval: F,
    ) -> Time
    where
        G: GroupLogSource,
        F: FnMut(
            &mut Vec<LeafMetrics>,
            &mut Vec<LeafMetrics>,
            Option<&mut Vec<SlotInput>>,
        ) -> LeafMetrics,
    {
        let multiplier = self.gpu_time_multiplier;
        self.run_section_scaled(
            section, layer, iter_id, batch_id, groups, cache_key, now, multiplier, eval,
        )
    }

    /// [`run_section`](Self::run_section) with the wall-time multiplier chosen
    /// by the caller.
    #[allow(clippy::too_many_arguments)]
    fn run_section_scaled<G, F>(
        &mut self,
        section: &'static str,
        layer: i16,
        iter_id: u64,
        batch_id: u64,
        groups: &G,
        cache_key: Option<&[u32]>,
        now: Time,
        multiplier: f64,
        eval: F,
    ) -> Time
    where
        G: GroupLogSource,
        F: FnMut(
            &mut Vec<LeafMetrics>,
            &mut Vec<LeafMetrics>,
            Option<&mut Vec<SlotInput>>,
        ) -> LeafMetrics,
    {
        let logs_row = self.policy.logs_iteration(iter_id);
        // Build the key (packed section name + the caller's small identity) and try a
        // hit. Reuses `key_scratch`, so a hit allocates nothing.
        if let Some(ck) = cache_key {
            self.key_scratch.clear();
            let name = section.as_bytes();
            self.key_scratch.push(name.len() as u32);
            for chunk in name.chunks(4) {
                let mut w = 0u32;
                for (i, &b) in chunk.iter().enumerate() {
                    w |= (b as u32) << (8 * i);
                }
                self.key_scratch.push(w);
            }
            self.key_scratch.extend_from_slice(ck);

            // Hit: the section already ran on this exact input (a prior layer of this
            // iteration, or a repeated ffn batch). Replay the memoized result. The
            // `cost_log` row still uses THIS call's iter_id / batch_id / wall_start /
            // layer — only the input-determined `agg` / `slots` / `slot_inputs` come
            // from the snapshot — so the row is byte-identical to a fresh eval's.
            if let Some(snap) = self.cache.get(self.key_scratch.as_slice()) {
                let agg = snap.agg;
                if let Some(logger) = self.logger.as_mut().filter(|_| logs_row) {
                    groups.fill_group_log(&mut self.groups);
                    let entry = CostLogEntry {
                        worker_id: self.worker_id.0,
                        iter_id,
                        batch_id,
                        wall_start_ms: now.as_ms(),
                        total_time_ms: agg.m.time_ms as f64,
                        energy_j: agg.m.energy_j as f64,
                        section,
                        layer,
                        group_len: 0,
                        slot_len: 0,
                        slot_input_len: 0,
                    };
                    if let Err(e) =
                        logger.record(entry, &snap.slots, &mut self.groups, &snap.slot_inputs)
                    {
                        tracing::warn!("cost_log record failed: {e}");
                    }
                }
                return wall_time(&agg, multiplier);
            }
        }

        // Miss (or un-cached): evaluate, write the row. Capture per-leaf inputs only on
        // the path that will actually write the row — the `*_with_inputs` clone per leaf
        // is part of the cost_log contract, so we don't pay it when no row is written.
        // A cached section still captures under a logger: a later hit may land on a
        // logged iteration and must replay the inputs with the result.
        let capture = self.logger.is_some() && (logs_row || cache_key.is_some());
        let mut eval = eval;
        let agg = eval(
            &mut self.slots,
            &mut self.scratch,
            capture.then_some(&mut self.slot_inputs),
        );
        // A slot no kernel covers answered a placeholder 0 ms. A missing
        // measurement must fail the run, never price as free work: re-run the
        // eval with input capture to name the slot, then abort.
        if agg.coverage.contains(CoverageFlags::NO_COVERAGE) {
            eval(&mut self.slots, &mut self.scratch, Some(&mut self.slot_inputs));
            panic!(
                "{}",
                uncovered_slots_message(&self.manifest, section, &self.slots, &self.slot_inputs)
            );
        }
        if let Some(logger) = self.logger.as_mut().filter(|_| logs_row) {
            groups.fill_group_log(&mut self.groups);
            let entry = CostLogEntry {
                worker_id: self.worker_id.0,
                iter_id,
                batch_id,
                wall_start_ms: now.as_ms(),
                total_time_ms: agg.m.time_ms as f64,
                energy_j: agg.m.energy_j as f64,
                section,
                layer,
                // Filled by `logger.record` from the slice lengths.
                group_len: 0,
                slot_len: 0,
                slot_input_len: 0,
            };
            if let Err(e) = logger.record(entry, &self.slots, &mut self.groups, &self.slot_inputs) {
                tracing::warn!("cost_log record failed: {e}");
            }
        }
        // Memoize for future hits (`key_scratch` still holds this call's key, untouched
        // by eval/record). With no logger, hits emit no row, so keep just `agg` (empty
        // slot vecs -> no per-entry allocation on the sim-speed path). Clone (not
        // `take`) preserves the worker's reusable buffer capacity.
        if cache_key.is_some() {
            let snap = SectionSnapshot {
                agg,
                slots: if capture {
                    self.slots.clone()
                } else {
                    Vec::new()
                },
                slot_inputs: if capture {
                    self.slot_inputs.clone()
                } else {
                    Vec::new()
                },
            };
            if self.cache.len() >= COST_CACHE_CAP {
                self.cache.clear();
            }
            self.cache.insert(self.key_scratch.as_slice().into(), snap);
        }
        wall_time(&agg, multiplier)
    }

    /// Iter-wise convenience over [`run_section`](Self::run_section): the whole
    /// iteration is one fused `eval_iter`, logged as a single `iter` section (no
    /// per-layer split, one batch → `batch_id = 0`). Returns the iter's wall time
    /// (the worker adds it to `now` for `compute_end`). Picks `eval_iter_with_inputs`
    /// vs `eval_iter` automatically based on whether a logger is attached.
    pub fn run_iter<M: IterwiseUnifiedModel + ?Sized>(
        &mut self,
        model: &M,
        arch_input: &UnifiedArchInput,
        iter_id: u64,
        now: Time,
    ) -> Time {
        // One batch per iteration today; AFD/TBO emit several batches sharing an
        // iter_id with distinct batch_id via `run_section` instead.
        // `run_section_scaled` applies the stage's multiplier and returns wall Time.
        let multiplier =
            self.iter_multiplier(arch_input.groups.iter().any(|g| g.prefill_tokens > 0));
        let eval = |slots: &mut Vec<LeafMetrics>,
                    scratch: &mut Vec<LeafMetrics>,
                    inputs: Option<&mut Vec<SlotInput>>| match inputs {
            Some(i) => model.eval_iter_with_inputs(arch_input, slots, scratch, i),
            None => model.eval_iter(arch_input, slots, scratch),
        };
        // `None` cache key: one fused eval per iteration — nothing to memoize.
        if model.logs_decode_kv_lens() {
            let groups = DecodeKvLensGroupLog {
                groups: &arch_input.groups,
            };
            self.run_section_scaled("iter", -1, iter_id, 0, &groups, None, now, multiplier, eval)
        } else {
            self.run_section_scaled(
                "iter",
                -1,
                iter_id,
                0,
                &arch_input.groups,
                None,
                now,
                multiplier,
                eval,
            )
        }
    }

    /// The wall-time multiplier of one whole iteration: the prefill one when it
    /// schedules any prefill tokens, `gpu_time_multiplier` otherwise.
    fn iter_multiplier(&self, schedules_prefill: bool) -> f64 {
        if schedules_prefill {
            self.prefill_gpu_time_multiplier
        } else {
            self.gpu_time_multiplier
        }
    }

    /// [`run_iter`](Self::run_iter) for a speculating model. Same one fused
    /// `iter` section and stage multiplier, evaluated through the speculative
    /// face and logged through [`SpeculativeGroupLog`] so the row separates
    /// decode query rows from decode request count.
    pub fn run_speculative_iter<M: SpeculativeUnifiedModel + ?Sized>(
        &mut self,
        model: &M,
        arch_input: &SpeculativeArchInput,
        iter_id: u64,
        now: Time,
    ) -> Time {
        let multiplier =
            self.iter_multiplier(arch_input.groups.iter().any(|g| g.prefill_tokens > 0));
        self.run_section_scaled(
            "iter",
            -1,
            iter_id,
            0,
            &SpeculativeGroupLog {
                groups: &arch_input.groups,
                draft_tokens: arch_input.draft_tokens,
                max_model_len: model.max_model_len(),
            },
            None, // one fused eval per iteration — nothing to memoize
            now,
            multiplier,
            |slots, scratch, inputs| match inputs {
                Some(i) => model.eval_speculative_iter_with_inputs(arch_input, slots, scratch, i),
                None => model.eval_speculative_iter(arch_input, slots, scratch),
            },
        )
    }
}

/// The abort message for a section whose cost carries
/// [`CoverageFlags::NO_COVERAGE`]: every uncovered slot's name, kernel kind,
/// candidate backends, GPU and input.
fn uncovered_slots_message(
    manifest: &CostManifestDoc,
    section: &str,
    slots: &[LeafMetrics],
    inputs: &[SlotInput],
) -> String {
    let descs = manifest
        .sections
        .iter()
        .find(|s| s.section == section)
        .map(|s| s.manifest.slots.as_slice())
        .unwrap_or_default();
    let mut lines = vec![format!(
        "no profiled coverage for a slot in cost section `{section}`: no candidate backend \
         measured (or may extrapolate to) this input. Profile the missing rows (`launcher \
         <preset> --export-missing WORK.json`, then `kernel-profile fill`) or list a backend \
         that covers the input, rather than pricing the kernel at 0 ms."
    )];
    for (index, slot) in slots.iter().enumerate() {
        if !slot.coverage.contains(CoverageFlags::NO_COVERAGE) {
            continue;
        }
        let desc = descs.get(index);
        let config = desc.map(|d| &d.kernel_config);
        lines.push(format!(
            "  slot {index} {} kind={} backends={} gpu={} input={}",
            desc.map_or("?", |d| d.name.as_str()),
            desc.map_or("?", |d| d.kind.as_str()),
            config.and_then(|c| c.get("backends")).map_or("?".into(), |b| b.to_string()),
            config.and_then(|c| c.get("gpu_name")).map_or("?".into(), |g| g.to_string()),
            inputs
                .get(index)
                .and_then(|i| serde_json::to_string(i).ok())
                .unwrap_or_else(|| "?".into()),
        ));
    }
    lines.join("\n")
}

/// kernel-folded time → wall `Time`, applying the inter-kernel multiplier
/// (≥ 1.0). The single place the overhead enters the clock; `cost_log` rows are
/// written pre-scale (pure kernel) by the callers above, so folding a row's
/// `slot_time_ms` still reproduces its `total_time_ms`.
fn wall_time(agg: &LeafMetrics, multiplier: f64) -> Time {
    Time::from_ms(agg.m.time_ms as f64 * multiplier)
}

/// The per-row `input_section` source for [`CostBuffers::run_section`]. Different
/// arch sides describe their batch differently — the attn/iter sides carry the full
/// attention-shaped [`ArchGroupInput`], the ffn side only per-shard token counts —
/// so each lowers itself to the writer's `[GroupInputLog]` here, keeping the cost
/// path's input types honest about what they actually depend on.
pub trait GroupLogSource {
    /// Refill `dst` (cleared) with one [`GroupInputLog`] per shard.
    fn fill_group_log(&self, dst: &mut Vec<GroupInputLog>);
}

impl GroupLogSource for Vec<ArchGroupInput> {
    /// Full attention-shaped context: prefill kept as `(prefix, append)` chunk pairs;
    /// decode aggregated to a request count + total KV (the per-decode KV list is dropped).
    fn fill_group_log(&self, dst: &mut Vec<GroupInputLog>) {
        dst.clear();
        for g in self {
            dst.push(GroupInputLog {
                batch_tokens: g.batch_tokens,
                prefill_tokens: g.prefill_tokens,
                decode_request_count: g.decode_tokens,
                decode_kv_total: g.total_kv_len,
                prefill_chunk_pairs: g.prefill_chunk_pairs.clone(),
                // An ordinary decode request is exactly one query row, so the
                // two columns coincide here and diverge only under speculation.
                decode_query_rows: g.decode_tokens,
                speculative_geometry: None,
                decode_kv_lens: None,
            });
        }
    }
}

/// Borrowed [`GroupLogSource`] that also keeps every decode request's KV length,
/// for models whose necessary work is not linear in the KV total
/// ([`IterwiseUnifiedModel::logs_decode_kv_lens`]).
struct DecodeKvLensGroupLog<'a> {
    groups: &'a [ArchGroupInput],
}

impl GroupLogSource for DecodeKvLensGroupLog<'_> {
    fn fill_group_log(&self, dst: &mut Vec<GroupInputLog>) {
        dst.clear();
        for g in self.groups {
            dst.push(GroupInputLog {
                batch_tokens: g.batch_tokens,
                prefill_tokens: g.prefill_tokens,
                decode_request_count: g.decode_tokens,
                decode_kv_total: g.total_kv_len,
                prefill_chunk_pairs: g.prefill_chunk_pairs.clone(),
                decode_query_rows: g.decode_tokens,
                speculative_geometry: None,
                decode_kv_lens: Some(g.decode_kv_lens.clone()),
            });
        }
    }
}

impl GroupLogSource for Vec<u32> {
    /// Ffn side: only the per-shard token count is meaningful — the attention-shaped
    /// fields stay zero/empty (the ffn cost never read them).
    fn fill_group_log(&self, dst: &mut Vec<GroupInputLog>) {
        dst.clear();
        for &batch_tokens in self {
            dst.push(GroupInputLog {
                batch_tokens,
                prefill_tokens: 0,
                decode_request_count: 0,
                decode_kv_total: 0,
                prefill_chunk_pairs: Vec::new(),
                decode_query_rows: 0,
                speculative_geometry: None,
                decode_kv_lens: None,
            });
        }
    }
}

/// Borrowed [`GroupLogSource`] over a speculative iteration's groups.
///
/// A wrapper rather than an impl on `Vec<SpeculativeArchGroupInput>` because the
/// two decode columns are distinct quantities here: `decode_request_count` counts
/// requests, `decode_query_rows` counts the verify rows those requests submit.
/// Borrowing keeps the held [`SpeculativeArchInput`] buffer intact — the log row
/// is written from it, not from a copy of it.
struct SpeculativeGroupLog<'a> {
    groups: &'a [SpeculativeArchGroupInput],
    draft_tokens: u32,
    max_model_len: u32,
}

impl GroupLogSource for SpeculativeGroupLog<'_> {
    fn fill_group_log(&self, dst: &mut Vec<GroupInputLog>) {
        dst.clear();
        for g in self.groups {
            dst.push(GroupInputLog {
                batch_tokens: g.batch_tokens,
                prefill_tokens: g.prefill_tokens,
                decode_request_count: g.decode_requests.len() as u32,
                decode_kv_total: g.total_kv_len,
                prefill_chunk_pairs: g.prefill_chunk_pairs.clone(),
                // The verify width makes these diverge: one request submits
                // `draft_tokens + 1` rows.
                decode_query_rows: g.decode_tokens,
                speculative_geometry: Some(crate::log::rows::SpeculativeGeometryLog {
                    draft_tokens: self.draft_tokens,
                    max_model_len: self.max_model_len,
                    decode: g
                        .decode_requests
                        .iter()
                        .map(|r| (r.kv_len, r.query_len))
                        .collect(),
                }),
                decode_kv_lens: None,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::cell::Cell;
    use std::fs::File;

    use arrow_array::{Float64Array, Int16Array, UInt64Array};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use tempfile::tempdir;

    use crate::timing::{CostManifest, CoverageFlags, FlatCostNode, LeafDesc, Metrics4};

    fn leaf(time_ms: f32) -> LeafMetrics {
        LeafMetrics {
            m: Metrics4 {
                time_ms,
                flops: 0.0,
                bytes: 0.0,
                energy_j: 0.0,
            },
            coverage: CoverageFlags::EMPTY,
            backend_index: LeafMetrics::NO_BACKEND,
            routing_imbalance_ms: 0.0,
        }
    }

    /// One decode-only attention group with the given per-request KV lengths.
    fn grp(kv: &[u32]) -> ArchGroupInput {
        ArchGroupInput {
            batch_tokens: kv.len() as u32,
            prefill_tokens: 0,
            decode_tokens: kv.len() as u32,
            prefill_chunk_pairs: Vec::new(),
            decode_kv_lens: kv.to_vec(),
            total_kv_len: kv.iter().sum(),
        }
    }

    fn trivial_manifest() -> CostManifestDoc {
        CostManifestDoc::single(
            "attn",
            CostManifest {
                slots: vec![LeafDesc {
                    name: "m.test".to_owned(),
                    kind: "unit".to_owned(),
                    kernel_config: serde_json::json!({"shape": 1, "backends": ["torch"]}),
                }],
                nodes: vec![FlatCostNode::Leaf(0)],
                node_labels: vec![None],
            },
        )
    }

    /// A slot no kernel covers aborts the run, naming the slot, its kind,
    /// backends and input, instead of pricing the iteration with a 0-ms leaf.
    #[test]
    #[should_panic(
        expected = "slot 0 m.test kind=unit backends=[\"torch\"] gpu=? input={\"num_tokens\":1020}"
    )]
    fn an_uncovered_slot_aborts_the_run() {
        let mut cost = CostBuffers::new(
            None,
            CostLogPolicy::Full,
            "attn",
            WorkerId(0),
            &trivial_manifest(),
            1.0,
        );
        let a = vec![grp(&[10])];
        cost.run_section("attn", 0, 0, 0, &a, None, Time::from_ms(0.0), |slots, _sc, inputs| {
            slots.clear();
            slots.push(LeafMetrics::MISS);
            if let Some(inputs) = inputs {
                inputs.clear();
                inputs.push(crate::timing::kernels::ElementwiseKernelInput { num_tokens: 1020 }.into());
            }
            LeafMetrics::MISS
        });
    }

    /// With no logger (the sim-speed path), a repeated `(section, cache_key)` hits the
    /// cache: the eval closure is skipped and the *cached* aggregate is returned. A
    /// distinct key or a distinct section misses; `None` never caches.
    #[test]
    fn cache_hit_skips_eval_and_returns_cached_agg() {
        let mut cost = CostBuffers::new(
            None,
            CostLogPolicy::Full,
            "attn",
            WorkerId(0),
            &trivial_manifest(),
            1.0,
        );
        let a = vec![grp(&[10, 11])];
        let b = vec![grp(&[10, 12])];
        let (ka, kb) = ([7u32], [8u32]); // cheap caller identities (e.g. iter/slot)
        let now = Time::from_ms(0.0);
        let calls = Cell::new(0u32);

        let m0 = cost.run_section("attn", 0, 0, 0, &a, Some(&ka), now, |slots, _sc, _in| {
            calls.set(calls.get() + 1);
            slots.clear();
            leaf(2.5)
        });
        // Same key, next layer: hit. The passed closure returns 777, but the hit must
        // ignore it and replay the cached 2.5 (and never invoke the closure).
        let m1 = cost.run_section("attn", 1, 0, 0, &a, Some(&ka), now, |slots, _sc, _in| {
            calls.set(calls.get() + 1);
            slots.clear();
            leaf(777.0)
        });
        assert_eq!(calls.get(), 1, "identical (section, cache_key) must hit");
        // run_section returns wall Time (× gpu_time_multiplier = 1.0 here).
        assert_eq!(m0.as_ms(), 2.5);
        assert_eq!(
            m1.as_ms(),
            2.5,
            "hit replays the cached agg, not the closure"
        );

        // Distinct key -> miss.
        cost.run_section("attn", 2, 0, 0, &b, Some(&kb), now, |slots, _sc, _in| {
            calls.set(calls.get() + 1);
            slots.clear();
            leaf(3.0)
        });
        assert_eq!(calls.get(), 2, "a distinct cache_key must miss");

        // Distinct section, same key -> miss (section is part of the key).
        cost.run_section(
            "prologue",
            0,
            0,
            0,
            &a,
            Some(&ka),
            now,
            |slots, _sc, _in| {
                calls.set(calls.get() + 1);
                slots.clear();
                leaf(9.0)
            },
        );
        assert_eq!(
            calls.get(),
            3,
            "a distinct section must miss even with same key"
        );

        // `None` never caches: repeats always re-eval.
        cost.run_section("attn", 3, 0, 0, &a, None, now, |slots, _sc, _in| {
            calls.set(calls.get() + 1);
            slots.clear();
            leaf(1.0)
        });
        cost.run_section("attn", 4, 0, 0, &a, None, now, |slots, _sc, _in| {
            calls.set(calls.get() + 1);
            slots.clear();
            leaf(1.0)
        });
        assert_eq!(calls.get(), 5, "cache_key=None must always eval");
    }

    /// `gpu_time_multiplier > 1` scales the RETURNED wall Time (× mult) while the
    /// eval's kernel-folded time is untouched — the overhead lives only in the Time
    /// the worker advances its clock by, never in the kernel cost itself. The cache
    /// hit replays the same scaled wall Time.
    #[test]
    fn gpu_time_multiplier_scales_returned_wall_time() {
        let mut cost = CostBuffers::new(
            None,
            CostLogPolicy::Full,
            "attn",
            WorkerId(0),
            &trivial_manifest(),
            2.0,
        );
        let a = vec![grp(&[10, 11])];
        let now = Time::from_ms(0.0);
        // kernel-folded time = 2.5ms; wall = 2.5 × 2.0 = 5.0ms.
        let miss = cost.run_section(
            "attn",
            0,
            0,
            0,
            &a,
            Some(&[7u32]),
            now,
            |slots, _sc, _in| {
                slots.clear();
                leaf(2.5)
            },
        );
        assert_eq!(miss.as_ms(), 5.0);
        // A cache hit (same section+key) replays the same scaled wall Time.
        let hit = cost.run_section(
            "attn",
            1,
            0,
            0,
            &a,
            Some(&[7u32]),
            now,
            |slots, _sc, _in| {
                slots.clear();
                leaf(999.0)
            },
        );
        assert_eq!(hit.as_ms(), 5.0);
    }

    /// A prefill multiplier scales only iterations that schedule prefill tokens;
    /// a decode-only iteration keeps `gpu_time_multiplier`, and without the
    /// override both stages share it.
    #[test]
    fn prefill_multiplier_scales_only_prefill_bearing_iterations() {
        let model = crate::test_helpers::FakeModel::for_ms(2.0);
        let decode = UnifiedArchInput {
            redistributed_prefix_tokens: Vec::new(),
            groups: vec![grp(&[100, 200])],
            tokens_per_source_rank: Vec::new(),
            back_pass: None,
        };
        let mut mixed = decode.clone();
        mixed.groups[0].prefill_tokens = 512;
        mixed.groups[0].batch_tokens += 512;
        let now = Time::from_ms(0.0);

        let mut staged = CostBuffers::new(
            None,
            CostLogPolicy::Full,
            "iter",
            WorkerId(0),
            &trivial_manifest(),
            1.25,
        )
        .with_prefill_gpu_time_multiplier(Some(1.5));
        assert_eq!(staged.run_iter(&model, &decode, 0, now).as_ms(), 2.5);
        assert_eq!(staged.run_iter(&model, &mixed, 1, now).as_ms(), 3.0);

        let mut single = CostBuffers::new(
            None,
            CostLogPolicy::Full,
            "iter",
            WorkerId(0),
            &trivial_manifest(),
            1.25,
        )
        .with_prefill_gpu_time_multiplier(None);
        assert_eq!(single.run_iter(&model, &decode, 0, now).as_ms(), 2.5);
        assert_eq!(single.run_iter(&model, &mixed, 1, now).as_ms(), 2.5);
    }

    /// The speculative face picks its multiplier by the same prefill test.
    #[test]
    fn prefill_multiplier_scales_prefill_bearing_verify_passes() {
        struct TwoMsSpeculativeModel;
        impl SpeculativeUnifiedModel for TwoMsSpeculativeModel {
            fn eval_speculative_iter(
                &self,
                _batch: &SpeculativeArchInput,
                _slots: &mut Vec<LeafMetrics>,
                _scratch: &mut Vec<LeafMetrics>,
            ) -> LeafMetrics {
                LeafMetrics {
                    m: Metrics4 {
                        time_ms: 2.0,
                        flops: 0.0,
                        bytes: 0.0,
                        energy_j: 0.0,
                    },
                    coverage: CoverageFlags::EMPTY,
                    backend_index: LeafMetrics::NO_BACKEND,
                    routing_imbalance_ms: 0.0,
                }
            }
            fn kv_cache_layout(&self) -> crate::arch::kv_layout::KvCacheLayout {
                crate::arch::kv_layout::KvCacheLayout::new().with_part(
                    crate::arch::kv_layout::KvCachePart::per_token(
                        "kv",
                        1,
                        crate::arch::kv_layout::KvPrecision::FP8_E4M3,
                    ),
                )
            }
            fn max_model_len(&self) -> u32 {
                4096
            }
            fn gpus_per_replica(&self) -> u16 {
                1
            }
        }
        let decode = SpeculativeArchInput {
            draft_tokens: 3,
            groups: vec![SpeculativeArchGroupInput {
                batch_tokens: 4,
                decode_tokens: 4,
                ..Default::default()
            }],
            tokens_per_source_rank: Vec::new(),
            dsa_cp: Vec::new(),
        };
        let mut mixed = decode.clone();
        mixed.groups[0].prefill_tokens = 512;
        mixed.groups[0].batch_tokens += 512;
        let now = Time::from_ms(0.0);

        let mut staged = CostBuffers::new(
            None,
            CostLogPolicy::Full,
            "iter",
            WorkerId(0),
            &trivial_manifest(),
            1.25,
        )
        .with_prefill_gpu_time_multiplier(Some(1.5));
        let model = TwoMsSpeculativeModel;
        assert_eq!(
            staged.run_speculative_iter(&model, &decode, 0, now).as_ms(),
            2.5
        );
        assert_eq!(
            staged.run_speculative_iter(&model, &mixed, 1, now).as_ms(),
            3.0
        );
    }

    /// With a logger attached, every call still emits one `cost_log` row (a hit does
    /// not suppress logging), and the row carries THIS call's `layer` while sharing the
    /// cached `total_time_ms`.
    #[test]
    fn cache_hit_still_emits_logrow_with_per_call_layer() {
        let dir = tempdir().unwrap();
        let mut cost = CostBuffers::new(
            Some(dir.path().to_path_buf()),
            CostLogPolicy::Full,
            "attn",
            WorkerId(0),
            &trivial_manifest(),
            1.0,
        );
        let a = vec![grp(&[10, 11])];
        let b = vec![grp(&[10, 12])];
        let (ka, kb) = ([7u32], [8u32]);
        let now = Time::from_ms(0.0);

        // layer 0, key a: miss (total_time_ms 2.5).
        cost.run_section("attn", 0, 0, 0, &a, Some(&ka), now, |slots, _sc, _in| {
            slots.clear();
            slots.push(leaf(2.5));
            leaf(2.5)
        });
        // layer 1, key a: hit. Closure returns 777 but must be skipped -> row logs 2.5.
        cost.run_section("attn", 1, 0, 0, &a, Some(&ka), now, |slots, _sc, _in| {
            slots.clear();
            slots.push(leaf(777.0));
            leaf(777.0)
        });
        // layer 2, key b: miss (3.0).
        cost.run_section("attn", 2, 0, 0, &b, Some(&kb), now, |slots, _sc, _in| {
            slots.clear();
            slots.push(leaf(3.0));
            leaf(3.0)
        });
        drop(cost); // flush + join the writer thread

        let path = dir.path().join("raw/cost_log/worker_attn_0.parquet");
        let mut reader = ParquetRecordBatchReaderBuilder::try_new(File::open(&path).unwrap())
            .unwrap()
            .build()
            .unwrap();
        let batch = reader.next().unwrap().unwrap();
        assert_eq!(
            batch.num_rows(),
            3,
            "every call (hit or miss) emits one row"
        );
        // Schema column order: 5 = total_time_ms, 12 = layer (see cost_log_schema).
        let ttm = batch
            .column(5)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        let layer = batch
            .column(12)
            .as_any()
            .downcast_ref::<Int16Array>()
            .unwrap();
        assert_eq!((layer.value(0), layer.value(1), layer.value(2)), (0, 1, 2));
        assert!((ttm.value(0) - 2.5).abs() < 1e-9);
        assert!(
            (ttm.value(1) - 2.5).abs() < 1e-9,
            "hit re-logs the cached time"
        );
        assert!((ttm.value(2) - 3.0).abs() < 1e-9);
    }

    fn logged_iter_ids(dir: &std::path::Path) -> Vec<u64> {
        let path = dir.join("raw/cost_log/worker_attn_0.parquet");
        let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(&path).unwrap())
            .unwrap()
            .build()
            .unwrap();
        let mut ids = Vec::new();
        for batch in reader {
            let batch = batch.unwrap();
            let column = batch
                .column_by_name("iter_id")
                .unwrap()
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap()
                .clone();
            ids.extend(column.values().iter().copied());
        }
        ids
    }

    /// Under `stride`, only iterations whose id is a multiple of the stride write
    /// rows, while every call still returns its full time. Inputs are captured for
    /// a logged row, and for a cached section on any iteration (a later logged hit
    /// replays them), but not for an unlogged, uncached eval.
    #[test]
    fn stride_logs_only_multiples_and_keeps_inputs_for_cached_hits() {
        let dir = tempdir().unwrap();
        let mut cost = CostBuffers::new(
            Some(dir.path().to_path_buf()),
            CostLogPolicy::Stride {
                iterations: std::num::NonZeroU32::new(2).unwrap(),
            },
            "attn",
            WorkerId(0),
            &trivial_manifest(),
            1.0,
        );
        let a = vec![grp(&[10, 11])];
        let now = Time::from_ms(0.0);
        let mut captured = Vec::new();
        let mut total = Time::from_ms(0.0);
        for iter_id in 0..5u64 {
            total += cost.run_section(
                "attn",
                -1,
                iter_id,
                0,
                &a,
                None,
                now,
                |slots, _sc, inputs| {
                    captured.push((iter_id, inputs.is_some()));
                    slots.clear();
                    slots.push(leaf(1.0));
                    leaf(1.0)
                },
            );
        }
        assert!(
            (total.as_ms() - 5.0).abs() < 1e-9,
            "every iteration is timed"
        );
        assert_eq!(
            captured,
            vec![(0, true), (1, false), (2, true), (3, false), (4, true)]
        );
        // Iteration 5 misses the cache unlogged (still captures), 6 hits it logged.
        let key = [9u32];
        let mut cached_capture = None;
        cost.run_section(
            "attn",
            0,
            5,
            0,
            &a,
            Some(&key),
            now,
            |slots, _sc, inputs| {
                cached_capture = Some(inputs.is_some());
                slots.clear();
                slots.push(leaf(1.0));
                leaf(1.0)
            },
        );
        cost.run_section("attn", 0, 6, 0, &a, Some(&key), now, |_slots, _sc, _in| {
            panic!("a repeated cache key must hit")
        });
        assert_eq!(cached_capture, Some(true));
        drop(cost);
        assert_eq!(logged_iter_ids(dir.path()), vec![0, 2, 4, 6]);
    }

    /// `off` opens no writer: no `cost_log` and no `cost_manifest` appear.
    #[test]
    fn off_writes_no_cost_log_or_manifest() {
        let dir = tempdir().unwrap();
        let mut cost = CostBuffers::new(
            Some(dir.path().to_path_buf()),
            CostLogPolicy::Off,
            "attn",
            WorkerId(0),
            &trivial_manifest(),
            1.0,
        );
        let a = vec![grp(&[10, 11])];
        let time = cost.run_section(
            "attn",
            -1,
            0,
            0,
            &a,
            None,
            Time::from_ms(0.0),
            |slots, _sc, inputs| {
                assert!(inputs.is_none());
                slots.clear();
                leaf(2.0)
            },
        );
        drop(cost);
        assert!((time.as_ms() - 2.0).abs() < 1e-9);
        assert!(!dir.path().join("raw/cost_log").exists());
        assert!(!dir.path().join("raw/cost_manifest").exists());
    }

    /// `off` in a log_dir an earlier run wrote to removes that run's parquet,
    /// failure marker and manifest for the same worker, so they are not read as
    /// this run's; another worker's files stay.
    #[test]
    fn off_removes_an_earlier_runs_files_for_the_worker() {
        let dir = tempdir().unwrap();
        let cost_dir = dir.path().join("raw/cost_log");
        let manifest_dir = dir.path().join("raw/cost_manifest");
        std::fs::create_dir_all(&cost_dir).unwrap();
        std::fs::create_dir_all(&manifest_dir).unwrap();
        let stale = [
            cost_dir.join("worker_attn_0.parquet"),
            cost_dir.join("worker_attn_0.error"),
            manifest_dir.join("worker_attn_0.json"),
        ];
        let other = cost_dir.join("worker_attn_1.parquet");
        for path in stale.iter().chain([&other]) {
            std::fs::write(path, b"earlier run").unwrap();
        }
        drop(CostBuffers::new(
            Some(dir.path().to_path_buf()),
            CostLogPolicy::Off,
            "attn",
            WorkerId(0),
            &trivial_manifest(),
            1.0,
        ));
        for path in &stale {
            assert!(!path.exists(), "{path:?} survived");
        }
        assert!(other.exists());
        assert!(crate::log::cost_log_failures(dir.path())
            .unwrap()
            .is_empty());
    }
}
