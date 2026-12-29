//! L4 ↔ L5 data contract: the per-iteration `ArchInput` a worker hands to a
//! model_arch, plus the iter-wise query trait. See L4 design.md §3.1 / §4.1.
//!
//! The iter-wise contract ([`IterwiseUnifiedModel`]) is used by co-located
//! attn+ffn workers: barebone/unified, HP unified, and the PD prefill/decode
//! worker pair. The layer-wise AFD contract ([`AttnLayerwiseModel`] /
//! [`FfnLayerwiseModel`] with [`AttnArchInput`] / [`FfnArchInput`]) splits a model
//! at the per-layer attn/ffn boundary so the two disaggregated worker pools can
//! interleave attn-of-layer-N with ffn-of-layer-(N-1).

pub mod kv_layout;
pub mod weight_layout;

use std::sync::Arc;

use crate::kv_layout::KvCacheLayout;
use crate::weight_layout::WeightLayout;
use kernel::{CostManifest, CostManifestDoc, LeafMetrics, SlotInput};

/// The host tier of a KV cache split between GPU and host memory (SGLang
/// HiSparse). Same "total over the attention ranks of one KV partition"
/// convention as [`IterwiseUnifiedModel::kv_cache_layout`].
///
/// A request's GPU footprint is the layout's bytes at its context: the layout
/// of an offloading arch leaves the offloaded part out and declares
/// `device_bytes_per_request` as a per-request part. Its host footprint is
/// `context * host_bytes_per_token`, and the host tier of one KV partition
/// holds at most `host_bytes_per_partition`. Admission must fit both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvHostOffload {
    /// Fixed GPU bytes one request holds whatever its context: the device
    /// buffer the sparse attention reads from. The arch's layout carries it
    /// as its [`op::hisparse::DEVICE_BUFFER_PART`] part.
    pub device_bytes_per_request: u64,
    /// Host bytes one context token occupies.
    pub host_bytes_per_token: u64,
    /// Host memory one KV partition may use.
    pub host_bytes_per_partition: u64,
    /// Under `hisparse_prefill: load_once`, the latent bytes per context
    /// token a prefilling request holds on the GPU from admission until its
    /// prefill ends, and its round reads from the host; 0 otherwise.
    pub prefill_latent_bytes_per_token: u64,
}

/// One attention/FFN group view for an iter-wise batch. Local/unified and PD
/// prefill/decode workers usually pass one group; HP/DP-attn variants may pass
/// multiple groups.
#[derive(Clone, Debug, Default)]
pub struct ArchGroupInput {
    /// Tokens this group processes this forward pass.
    pub batch_tokens: u32,
    /// Of those, the prefill portion (token count).
    pub prefill_tokens: u32,
    /// Of those, the decode portion (= `decode_kv_lens.len()`).
    pub decode_tokens: u32,
    /// Per prefill/chunked request: `(prefix_len, append_len)`.
    pub prefill_chunk_pairs: Vec<(u32, u32)>,
    /// KV length per decode request (one `q = 1` token each).
    pub decode_kv_lens: Vec<u32>,
    /// Cumulative KV occupancy for this group (KV-cache pressure).
    pub total_kv_len: u32,
}

impl ArchGroupInput {
    /// Requests represented by this group's current non-speculative iteration.
    ///
    /// Each listed prefill chunk and decode KV length owns one request and one
    /// lm-head row. Input modes with different logits semantics must use a
    /// different ArchInput type instead of adding optional axes here.
    pub fn request_count(&self) -> u32 {
        u32::try_from(self.prefill_chunk_pairs.len() + self.decode_kv_lens.len())
            .expect("ArchGroupInput request count must fit u32")
    }

    /// Reset to an empty group, retaining `Vec` capacity. Lets a worker refill a
    /// held `UnifiedArchInput` in place each iteration instead of allocating a
    /// fresh group + growing `decode_kv_lens` from zero every forward pass.
    pub fn clear(&mut self) {
        self.batch_tokens = 0;
        self.prefill_tokens = 0;
        self.decode_tokens = 0;
        self.total_kv_len = 0;
        self.prefill_chunk_pairs.clear();
        self.decode_kv_lens.clear();
    }
}

/// Whether vLLM's attention metadata runs a prefill chunk `(prefix, append)`
/// as a decode: one query token on top of a cached prefix.
///
/// That is the step an engine runs after a full prefix hit or a P/D KV
/// transfer (the prompt's last token recomputed). The model runner orders it
/// right after the decodes as a short extend
/// (`reorder_batch_to_split_decodes_and_prefills`, or `sort_batch_req_ids` in
/// the V2 runner), and `split_decodes_and_prefills`
/// (`vllm/v1/attention/backends/utils.py`, `treat_short_extends_as_decodes`
/// on by default) counts it a decode against a decode threshold of 1. A
/// speculative backend that requires uniform decode query lengths splits it
/// off again; the caller decides that. A one-token prompt (`prefix == 0`) has
/// no context and stays a prefill.
pub fn runs_as_decode(prefix: u32, append: u32) -> bool {
    append == 1 && prefix > 0
}

/// Split prefill chunks `(prefix, append)` the way vLLM's attention metadata
/// does ([`runs_as_decode`]): the chunks that still run as prefills, and the
/// context lengths (`prefix + 1`) of those that run as decodes, in order.
pub fn split_short_appends(prefill_chunk_pairs: &[(u32, u32)]) -> (Vec<(u32, u32)>, Vec<u32>) {
    let mut prefills = Vec::with_capacity(prefill_chunk_pairs.len());
    let mut decode_contexts = Vec::new();
    for &(prefix, append) in prefill_chunk_pairs {
        if runs_as_decode(prefix, append) {
            decode_contexts.push(prefix + append);
        } else {
            prefills.push((prefix, append));
        }
    }
    (prefills, decode_contexts)
}

#[cfg(test)]
mod arch_group_input_tests {
    use crate::ArchGroupInput;

    #[test]
    fn request_count_counts_prefill_and_decode_requests_not_tokens() {
        let group = ArchGroupInput {
            batch_tokens: 2048,
            prefill_tokens: 2047,
            decode_tokens: 1,
            prefill_chunk_pairs: vec![(0, 512), (0, 512), (0, 512), (0, 511)],
            decode_kv_lens: vec![512],
            total_kv_len: 2560,
        };

        assert_eq!(group.request_count(), 5);
    }

    /// Catches a one-token append after a cached prefix kept as a prefill, or
    /// a one-token prompt (no context) moved to the decodes.
    #[test]
    fn a_one_token_append_after_a_prefix_runs_as_a_decode() {
        let (prefills, decodes) =
            crate::split_short_appends(&[(70_000, 1), (0, 1), (500, 64), (8, 1)]);
        assert_eq!(prefills, [(0, 1), (500, 64)]);
        assert_eq!(decodes, [70_001, 9]);
    }
}

/// Unified worker's per-iteration input (attn view `groups` + ffn routing view
/// `tokens_per_source_rank`). Dense local has a single group and no routing.
#[derive(Clone, Debug, Default)]
pub struct UnifiedArchInput {
    /// Prefix tokens the attention ranks redistribute between them this step,
    /// one entry per request whose first chunk needs it (later chunks find
    /// the prefix on every rank): which tokens is the model's
    /// [`prefix_redistribution`](IterwiseUnifiedModel::prefix_redistribution).
    pub redistributed_prefix_tokens: Vec<u32>,
    pub groups: Vec<ArchGroupInput>,
    pub tokens_per_source_rank: Vec<u32>,
    /// Deferred back pass (`Some` only under a worker's back batching, see
    /// `worker::shared::back_stash`): the layers from a bounded-replay arch's
    /// cut on run this step only on these entries, `(prefix, rows)` per group,
    /// each the rows a finished (or, under the per-chunk rule, any) prefill
    /// chunk left in the stash. This step's own prefill rows stop after the
    /// cut layer's `write_kv`. Each entry owns one lm-head row. `None` is the
    /// ordinary forward, where the step's own rows run every layer.
    pub back_pass: Option<Vec<Vec<(u32, u32)>>>,
}

impl UnifiedArchInput {
    /// This step as a verify that drafted nothing: one row per decode request.
    /// The tier reads and the back pass have no speculative counterpart.
    pub fn without_drafts(&self) -> SpeculativeArchInput {
        let groups = self
            .groups
            .iter()
            .map(|group| SpeculativeArchGroupInput {
                batch_tokens: group.batch_tokens,
                prefill_tokens: group.prefill_tokens,
                decode_tokens: group.decode_tokens,
                prefill_chunk_pairs: group.prefill_chunk_pairs.clone(),
                decode_requests: group
                    .decode_kv_lens
                    .iter()
                    .map(|&kv_len| SpeculativeDecodeInput {
                        kv_len,
                        query_len: 1,
                        committed_rows: 1,
                    })
                    .collect(),
                total_kv_len: group.total_kv_len,
            })
            .collect();
        SpeculativeArchInput {
            draft_tokens: 0,
            groups,
            tokens_per_source_rank: self.tokens_per_source_rank.clone(),
            drafts_unused: false,
            dsa_cp: Vec::new(),
        }
    }
}

/// What an arch whose attention ranks replicate an active request's KV does
/// with a prefix the ranks hold once between them. It decides what the host
/// tiers store: once per partition, every rank holding and reading an equal
/// share over its own link, needs a redistribution to follow the read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PrefixRedistribution {
    /// None: every rank stores, and reads back over its own link, all of what
    /// it holds, replicas included.
    #[default]
    None,
    /// HBM keeps a retained context once between the ranks (it costs one
    /// copy), and so do the host tiers. A request's first chunk copies its
    /// whole resident prefix, read back or not, to every rank.
    WholePrefix,
    /// HBM keeps a retained context on every rank; the host tiers store it
    /// once. A request's first chunk gathers what it read from a tier.
    TierReads,
}

impl PrefixRedistribution {
    /// Whether the host tiers store a context once per partition.
    pub fn stores_tiers_once(self) -> bool {
        self != Self::None
    }
}

/// Iter-wise query face for co-located workers: one call costs the whole
/// iteration (embedding → layers → lm_head). `&UnifiedArchInput` is concrete on
/// the signature (no `dyn`); L5 binds via `<M: IterwiseUnifiedModel>` generic.
pub trait IterwiseUnifiedModel: Send + Sync + 'static {
    /// Reject a batch this model cannot cost, with the reason, before any
    /// eval. `eval_iter` panics on the same batches; callers that take input
    /// from outside the simulator (timing-predict) check first.
    fn check_input(&self, _batch: &UnifiedArchInput) -> Result<(), String> {
        Ok(())
    }

    /// How a prefix stored once between the attention ranks comes back to
    /// every rank that keeps a replica of it. A model that answers anything
    /// but [`PrefixRedistribution::None`] prices the move in the step that
    /// lists it (`UnifiedArchInput::redistributed_prefix_tokens`).
    fn prefix_redistribution(&self) -> PrefixRedistribution {
        PrefixRedistribution::None
    }

    /// Rows a deferred back pass keeps per request past the replay cut, when
    /// the model's rule differs from its cache's sliding window (DeepInfer's
    /// YoCo keeps 140 for a 128 window). `None`: the sliding window.
    fn back_pass_window(&self) -> Option<u32> {
        None
    }

    /// The most requests the engine runs at once on one attention DP rank,
    /// prefilling or decoding, when the model fixes it: vLLM's
    /// `max_num_seqs`, or a plan whose captured graphs and per-request state
    /// slots hold that many. The worker admits no further request while that
    /// many are running. `None`: only KV capacity and the batch token budget
    /// bound it.
    fn max_running_requests(&self) -> Option<u32> {
        None
    }

    /// Per-iter cost of the whole iteration (embedding → layers → lm_head) via the
    /// compiled CostTree path: stream each leaf's [`LeafMetrics`] into `slots`
    /// (the caller's reused buffer — cleared + refilled to the manifest length),
    /// then aggregate the cached structure (the homogeneous-layer fold supplies
    /// `×num_layers`). Returns the aggregate: `.m.time_ms` is the per-iter sim
    /// clock, the rest is rolled-up flops/bytes/energy + coverage. `slots` is left
    /// holding the per-leaf breakdown so a `cost_log` row can carry it — callers
    /// that only want the clock just ignore the buffer (filling it is free: the
    /// eval pass materializes it either way). Models with no compiled CostTree
    /// clear `slots` and return their fixed aggregate. O(slots) flat writes, no
    /// per-tick allocation when the caller reuses the buffer.
    ///
    /// `scratch` is a second caller-owned buffer the CostTree aggregation reuses
    /// for its per-node rollup (one `LeafMetrics` per flat node); threading it in
    /// keeps the per-iter aggregate walk allocation-free. Callers reuse the same
    /// `scratch` across iterations; its contents are not meaningful on return.
    fn eval_iter(
        &self,
        batch: &UnifiedArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
    ) -> LeafMetrics;

    /// Like [`Self::eval_iter`], but also captures each leaf's typed kernel input
    /// into `inputs` (slot-aligned, in visit order) for the `cost_log`
    /// `slot_input` column. The default clears `inputs` and falls back to the
    /// non-capturing path — models with a compiled CostTree override it to record.
    /// The clone per leaf is paid only on this path; `eval_iter` stays untouched.
    fn eval_iter_with_inputs(
        &self,
        batch: &UnifiedArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>,
    ) -> LeafMetrics {
        inputs.clear();
        self.eval_iter(batch, slots, scratch)
    }

    /// The `cost_log` manifest: the ordered slots plus the flattened aggregation
    /// nodes, so a consumer can reproduce `total_time_ms` from a row's per-slot
    /// breakdown (the `Scale{n}` fold / `Sum` / `Max` operators, not just names).
    /// Empty (default) means the model has no compiled CostTree; models with one
    /// override it.
    fn cost_log_manifest(&self) -> CostManifest {
        CostManifest::empty()
    }

    /// What one request keeps in the KV cache, part by part (global attention,
    /// sliding windows, compressed indexers, recurrent states), with bytes summed
    /// over every rank of one KV partition. L5 sizes capacity, admission, prefix
    /// entries and PD transfers from it; see [`crate::kv_layout`].
    fn kv_cache_layout(&self) -> KvCacheLayout;

    /// The weights one replica keeps, layer by layer and part by part, at the
    /// precision this arch prices them; see [`crate::weight_layout`].
    /// `None`: the arch does not declare its weights yet.
    fn weight_layout(&self) -> Option<WeightLayout> {
        None
    }

    /// Bytes this model, run as one pipeline stage, sends to the next stage
    /// for `batch`, when that is not the pipeline's per-token activation size
    /// times the batch tokens (a stage that also forwards KV, or sends fewer
    /// rows than it received). `None`, the default, keeps that product.
    fn pipeline_send_bytes(&self, _batch: &UnifiedArchInput) -> Option<u64> {
        None
    }

    /// Whether the `cost_log` must keep each decode request's KV length.
    ///
    /// The default logs decode as a request count plus a KV total, which is all a
    /// model whose necessary work is linear in context needs. A sparse-attention
    /// model with a per-request top-k cap (GLM-5.3's kpool DSA) cannot recover its
    /// minimum work from the total, so it opts in; the independent labeler then
    /// reconstructs each request's exact causal interaction.
    fn logs_decode_kv_lens(&self) -> bool {
        false
    }

    /// The host tier of a KV cache split between GPU and host memory
    /// (SGLang HiSparse), or `None` (the default) for a GPU-resident cache.
    ///
    /// When `Some`, the per-token parts of [`Self::kv_cache_layout`] are only
    /// the part of a token's cache that stays on the GPU for the request's
    /// whole life, and the returned facts carry the rest: see
    /// [`KvHostOffload`].
    fn kv_host_offload(&self) -> Option<KvHostOffload> {
        None
    }

    /// GPUs one replica of this model spans. The model_arch is the source of truth
    /// for this: it resolved the parallel layout, so it knows the real extent — the
    /// EP span with TP/HP groups nested inside it, *not* a `tp×ep×hp` product. L5/L6
    /// only read it (to size the run's GPU inventory); they never derive it. A dense
    /// local arch returns 1.
    fn gpus_per_replica(&self) -> u16;

    /// Number of independent attention DP shards (HP groups) the worker must
    /// maintain — one KV partition state per shard, each seeing a different slice
    /// of the iteration batch (L4 §3.3 fan-out). Iter-wise archs with a single
    /// attention TP group return 1 (the default); a DP-attention arch returns
    /// `ffn_tp / attn_tp`.
    fn num_attn_dp_groups(&self) -> u16 {
        1
    }

    /// GPUs one attention shard (HP group) of this model spans — its attn-TP /
    /// head-parallel degree. This is the count of physical send/recv links a KV
    /// transfer rides on at this side of a PD handoff. Derived (`gpus_per_replica /
    /// num_attn_dp_groups`), so the arch owns it and L5/L6 only read — neither the
    /// prefill worker nor the PD flow re-derives the formula.
    fn num_attn_shards(&self) -> u16 {
        (self.gpus_per_replica() / self.num_attn_dp_groups().max(1)).max(1)
    }
}

/// A model picked at run time by its selector (`programs`), for the
/// generic workers: one virtual call per iteration, none per slot. Every
/// method is forwarded, the defaulted ones too: a new trait method must be
/// added here (clippy checks it), or the default would hide the model's.
#[deny(clippy::missing_trait_methods)]
impl IterwiseUnifiedModel for Arc<dyn IterwiseUnifiedModel> {
    fn check_input(&self, batch: &UnifiedArchInput) -> Result<(), String> {
        (**self).check_input(batch)
    }
    fn prefix_redistribution(&self) -> PrefixRedistribution {
        (**self).prefix_redistribution()
    }
    fn back_pass_window(&self) -> Option<u32> {
        (**self).back_pass_window()
    }
    fn max_running_requests(&self) -> Option<u32> {
        (**self).max_running_requests()
    }
    fn eval_iter(
        &self,
        batch: &UnifiedArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
    ) -> LeafMetrics {
        (**self).eval_iter(batch, slots, scratch)
    }
    fn eval_iter_with_inputs(
        &self,
        batch: &UnifiedArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>,
    ) -> LeafMetrics {
        (**self).eval_iter_with_inputs(batch, slots, scratch, inputs)
    }
    fn cost_log_manifest(&self) -> CostManifest {
        (**self).cost_log_manifest()
    }
    fn kv_cache_layout(&self) -> KvCacheLayout {
        (**self).kv_cache_layout()
    }
    fn weight_layout(&self) -> Option<WeightLayout> {
        (**self).weight_layout()
    }
    fn pipeline_send_bytes(&self, batch: &UnifiedArchInput) -> Option<u64> {
        (**self).pipeline_send_bytes(batch)
    }
    fn logs_decode_kv_lens(&self) -> bool {
        (**self).logs_decode_kv_lens()
    }
    fn kv_host_offload(&self) -> Option<KvHostOffload> {
        (**self).kv_host_offload()
    }
    fn gpus_per_replica(&self) -> u16 {
        (**self).gpus_per_replica()
    }
    fn num_attn_dp_groups(&self) -> u16 {
        (**self).num_attn_dp_groups()
    }
    fn num_attn_shards(&self) -> u16 {
        (**self).num_attn_shards()
    }
}

// ── speculative iter-wise contract ───────────────────────────────────────────
//
// A speculative iteration is not an ordinary iteration with more tokens. One
// decode request presents `k + 1` query rows to the target verify pass. The MTP
// first pass consumes those rows and recurrent passes consume endpoints, so
// "decode rows" and "decode requests"
// stop being the same number and the lm-head row count stops following either.
//
// `ArchGroupInput::request_count` documents the rule this obeys: an input mode
// with different logits semantics gets its own ArchInput type rather than an
// optional axis on the ordinary one. The same rule is applied one level up —
// the capability is a separate trait, so an ordinary recipe fails its type
// bound instead of selecting logits semantics through a runtime role branch,
// and a speculative model compiles its own CostTree instead of reusing the
// ordinary one with dead slots.

/// One decode request in a speculative verify batch.
///
/// Unlike [`ArchGroupInput::decode_kv_lens`], `query_len` is explicit because a
/// verify step may present more than one query row for one request. Keeping the
/// pair together prevents callers from recovering request count from the
/// query-row count.
///
/// The width is `draft_tokens + 1` except at the context limit, where vLLM's
/// scheduler clips it ([`Self::verify_query_len`]); such a boundary row ends
/// exactly at `max_model_len - 1`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpeculativeDecodeInput {
    /// Timing context visible to the final query row of this request's verify
    /// group. It includes all resident keys and every query row. Durable KV
    /// advances by accepted tokens.
    pub kv_len: u32,
    /// Query rows emitted for this request in the current verify group.
    pub query_len: u32,
    /// Of those rows, the ones this verify accepts (the target's own token
    /// plus the leading accepted drafts, `1..=query_len`): what a model that
    /// commits recurrent state after the verify folds in.
    pub committed_rows: u32,
}

impl SpeculativeDecodeInput {
    /// Query rows a resident request verifies this step: the full
    /// `draft_tokens + 1` window, clipped so the position after its last row,
    /// where the step samples, stays inside `max_model_len`.
    ///
    /// This is vLLM's scheduler rule, `num_new_tokens = min(num_new_tokens,
    /// max_model_len - num_computed_tokens - num_sampled_tokens_per_step)` with
    /// one sampled token per step; the drafts past the clip are not verified.
    /// `resident_kv` is that `num_computed_tokens`: the context before the
    /// pending target token. Zero means no room for even that token.
    pub fn verify_query_len(resident_kv: u64, draft_tokens: u32, max_model_len: u32) -> u32 {
        let room = u64::from(max_model_len).saturating_sub(resident_kv.saturating_add(1));
        u64::from(draft_tokens + 1).min(room) as u32
    }

    /// Validate this row against the verify width and the model limit, and its
    /// committed rows against the rows it runs, and
    /// return whether it is a clipped boundary row (fewer than
    /// `draft_tokens + 1` queries). A clipped row must end exactly at
    /// `max_model_len - 1`, the only place [`Self::verify_query_len`] produces
    /// it. A full-width row may end anywhere up to `max_model_len`, although
    /// [`Self::verify_query_len`] never ends one past `max_model_len - 1`: that
    /// slack is accepted for callers that do not clip (offline cases).
    pub fn check_verify_row(&self, draft_tokens: u32, max_model_len: u32) -> Result<bool, String> {
        let width = draft_tokens + 1;
        if !(1..=width).contains(&self.query_len) {
            return Err(format!(
                "query_len {} must be in 1..={width} (draft_tokens + 1)",
                self.query_len
            ));
        }
        if !(self.query_len..=max_model_len).contains(&self.kv_len) {
            return Err(format!(
                "kv_len {} must be in {}..={max_model_len}",
                self.kv_len, self.query_len
            ));
        }
        if !(1..=self.query_len).contains(&self.committed_rows) {
            return Err(format!(
                "committed_rows {} must be in 1..={} (query_len)",
                self.committed_rows, self.query_len
            ));
        }
        let clipped = self.query_len < width;
        if clipped && self.kv_len + 1 != max_model_len {
            return Err(format!(
                "a clipped verify row ({} of {width} queries) must end at max_model_len - 1 \
                 ({}), not kv_len {}",
                self.query_len,
                max_model_len - 1,
                self.kv_len
            ));
        }
        Ok(clipped)
    }
}

/// One attention/FFN group view for a speculative iter-wise batch.
#[derive(Clone, Debug, Default)]
pub struct SpeculativeArchGroupInput {
    /// Tokens this group processes this forward pass.
    pub batch_tokens: u32,
    /// Of those, the prefill portion (token count).
    pub prefill_tokens: u32,
    /// Of those, speculative decode query rows — **not** decode request count.
    pub decode_tokens: u32,
    /// Per prefill/chunked request: `(prefix_len, append_len)`.
    pub prefill_chunk_pairs: Vec<(u32, u32)>,
    /// Per speculative decode request: final KV length plus verify query rows.
    pub decode_requests: Vec<SpeculativeDecodeInput>,
    /// Cumulative resident KV before this verify pass (KV-cache pressure).
    /// `decode_requests[*].kv_len` is the final verify-row length instead.
    pub total_kv_len: u32,
}

impl SpeculativeArchGroupInput {
    /// Requests represented by this group, counting each decode request once
    /// however many verify rows it presents.
    pub fn request_count(&self) -> u32 {
        u32::try_from(self.prefill_chunk_pairs.len() + self.decode_requests.len())
            .expect("SpeculativeArchGroupInput request count must fit u32")
    }

    /// Reset to an empty group, retaining `Vec` capacity, so a worker can refill
    /// a held input in place each iteration.
    pub fn clear(&mut self) {
        self.batch_tokens = 0;
        self.prefill_tokens = 0;
        self.decode_tokens = 0;
        self.total_kv_len = 0;
        self.prefill_chunk_pairs.clear();
        self.decode_requests.clear();
    }
}

/// Speculative worker's per-iteration input. Deliberately separate from
/// [`UnifiedArchInput`]: decode query rows and decode request cardinality are
/// different quantities under draft/verify execution.
#[derive(Clone, Debug, Default)]
pub struct SpeculativeArchInput {
    /// Candidate positions drafted per request this iteration.
    ///
    /// This is **not** the number of draft forward passes, and the pass count is
    /// not derivable from it: a recurrent drafter (MTP, EAGLE) runs one pass per
    /// candidate, while a block-parallel drafter produces a whole block in one
    /// pass. The pass count belongs to whatever the model composes as its draft
    /// stage; this is only the candidate budget the verify pass must cover.
    ///
    /// It is also not the verify width. For a chain the width is `k + 1`, but a
    /// tree submits one row per tree node while advancing at most its depth, so
    /// per-request rows live in [`SpeculativeDecodeInput::query_len`] instead.
    /// Models validate this against the width they were built for; it selects a
    /// profiled kernel shape and therefore cannot vary per iteration.
    pub draft_tokens: u32,
    pub groups: Vec<SpeculativeArchGroupInput>,
    pub tokens_per_source_rank: Vec<u32>,
    /// No request of any group can use drafts proposed after this step: each is
    /// a prompt chunk short of the prompt's end, or samples its request's last
    /// output token. An engine that looks ahead then runs only the drafter's
    /// first pass, which keeps its KV in step (vLLM `Scheduler._drafts_unused`,
    /// agreed over the DP ranks); whether one does is the model's to say.
    pub drafts_unused: bool,
    /// Prefill chunks whose DSA layers run context-parallel this iteration
    /// (empty: every chunk's DSA runs on its owner rank). Only a model whose
    /// [`SpeculativeUnifiedModel::dsa_context_parallel`] is `Some` accepts any.
    pub dsa_cp: Vec<DsaCpChunk>,
}

/// One prefill chunk whose DSA layers run context-parallel over the
/// attention DP ranks. The chunk stays in its owner group's
/// `prefill_chunk_pairs`; `scope` says what moves to `segments`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DsaCpChunk {
    /// The attention DP rank (group) that owns the request.
    pub owner: u16,
    /// Index of the chunk in the owner group's `prefill_chunk_pairs`.
    pub pair_index: u32,
    /// Contiguous segments in rank order covering the chunk's append exactly;
    /// each rank's DSA computes its segment's queries at the segment's own
    /// prefix (the chunk's prefix plus the earlier segments).
    pub segments: Vec<DsaCpSegment>,
    /// Prefix KV tokens (every DSA layer) the owner broadcasts to the other
    /// ranks ahead of this chunk; 0 when they already hold it.
    pub broadcast_prefix_tokens: u32,
    pub scope: DsaCpScope,
}

/// What of a [`DsaCpChunk`] runs on its segments' ranks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DsaCpScope {
    /// Only the DSA attention: KDA, rows (mHC, FFN), logits and MoE tokens
    /// stay on the owner, which scatters the hidden rows to the segments and
    /// gathers the attention output back in each DSA layer.
    #[default]
    Dsa,
    /// Every sublayer: each segment's tokens are rows of its rank (mHC, FFN,
    /// MoE dispatch), its KDA layers run the segment and exchange the
    /// segments' states, and only the request's logits row stays with the
    /// owner. Needs [`DsaCpFacts::layer_scope`].
    Layer,
}

/// One rank's slice of a [`DsaCpChunk`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DsaCpSegment {
    pub rank: u16,
    /// Context before the segment's first query.
    pub prefix: u32,
    /// Queries (new tokens) the rank computes; positive.
    pub tokens: u32,
}

/// What a DSA context-parallel model declares to the worker
/// ([`SpeculativeUnifiedModel::dsa_context_parallel`]).
#[derive(Clone, Debug)]
pub struct DsaCpFacts {
    /// The KV a non-owner rank keeps as a copy of a CP request's context:
    /// the DSA parts only (MLA latent, indexer, kpool tail).
    pub copy_layout: KvCacheLayout,
    /// Attention DP ranks a CP chunk spans (all of them).
    pub ranks: u16,
    /// The model also prices [`DsaCpScope::Layer`] chunks.
    pub layer_scope: bool,
}

/// Iter-wise query face for a speculative co-located worker.
///
/// Mirrors [`IterwiseUnifiedModel`]'s reusable-buffer protocol but accepts only
/// [`SpeculativeArchInput`]. A model implements this **instead of**, not in
/// addition to, the ordinary trait: the two walk different compiled trees, so a
/// type that offered both would be two models wearing one name.
pub trait SpeculativeUnifiedModel: Send + Sync + 'static {
    /// Reject a batch this model cannot cost, with the reason, before any
    /// eval. `eval_speculative_iter` panics on the same batches; callers that take input
    /// from outside the simulator (timing-predict) check first.
    fn check_input(&self, _batch: &SpeculativeArchInput) -> Result<(), String> {
        Ok(())
    }

    /// Per-iter cost of one whole speculative iteration: the target verify pass
    /// over `k + 1` rows per decode request, then the `k` draft passes. Same
    /// `(slots, scratch) -> LeafMetrics` protocol as
    /// [`IterwiseUnifiedModel::eval_iter`].
    fn eval_speculative_iter(
        &self,
        batch: &SpeculativeArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
    ) -> LeafMetrics;

    /// Like [`Self::eval_speculative_iter`], but also captures each leaf's typed
    /// kernel input for the `cost_log` `slot_input` column.
    fn eval_speculative_iter_with_inputs(
        &self,
        batch: &SpeculativeArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>,
    ) -> LeafMetrics {
        inputs.clear();
        self.eval_speculative_iter(batch, slots, scratch)
    }

    /// The `cost_log` manifest for this model's own compiled tree. A speculative
    /// model's manifest is not the ordinary model's: the draft passes are real
    /// slots, so the two are structurally distinguishable in a cost-log row.
    fn cost_log_manifest(&self) -> CostManifest {
        CostManifest::empty()
    }

    /// The target model's layout plus the drafter's own cache parts. See
    /// [`IterwiseUnifiedModel::kv_cache_layout`].
    fn kv_cache_layout(&self) -> KvCacheLayout;

    /// The cache a PD decode rank takes a handed-off context into, which the
    /// prefill side's per-token bytes and states must match
    /// (`worker::kv::check_handoff_layouts`). Default: the rank's own
    /// [`Self::kv_cache_layout`]. An arch that keeps part of every context
    /// token outside that layout (in host DRAM, say) adds it here, so the
    /// hand-off still carries it.
    fn handoff_receiver_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout()
    }

    /// See [`IterwiseUnifiedModel::kv_host_offload`].
    fn kv_host_offload(&self) -> Option<KvHostOffload> {
        None
    }

    /// The target's weights plus the drafter's. See
    /// [`IterwiseUnifiedModel::weight_layout`].
    fn weight_layout(&self) -> Option<WeightLayout> {
        None
    }

    /// Maximum context accepted by the model's timing kernels. A verify
    /// window that would pass it is clipped
    /// ([`SpeculativeDecodeInput::verify_query_len`]).
    fn max_model_len(&self) -> u32;

    /// See [`IterwiseUnifiedModel::gpus_per_replica`].
    fn gpus_per_replica(&self) -> u16;

    /// See [`IterwiseUnifiedModel::num_attn_dp_groups`].
    fn num_attn_dp_groups(&self) -> u16 {
        1
    }

    /// See [`IterwiseUnifiedModel::num_attn_shards`].
    fn num_attn_shards(&self) -> u16 {
        (self.gpus_per_replica() / self.num_attn_dp_groups().max(1)).max(1)
    }

    /// Batch-token slots the drafter adds to every scheduled request, beyond
    /// the rows the request itself submits. vLLM charges them against
    /// `max_num_batched_tokens` for each request it schedules, decode or
    /// prefill chunk (`SpeculativeConfig.max_num_new_slots_for_drafting`): a
    /// parallel drafter such as DFlash runs K mask queries per request, which
    /// share the engine's input buffers. A sequential drafter (MTP, EAGLE)
    /// reuses the verify rows and adds none.
    fn drafting_slots_per_request(&self) -> u32 {
        0
    }

    /// The most requests the engine runs at once on one attention DP rank,
    /// prefilling or decoding, when the model fixes it: vLLM's
    /// `max_num_seqs`, or a plan whose captured graphs and per-request state
    /// slots hold that many. The worker admits no further request while that
    /// many are running. `None`: only KV capacity and the batch token budget
    /// bound it.
    fn max_running_requests(&self) -> Option<u32> {
        None
    }

    /// `Some` when the model compiled DSA context parallelism: it accepts
    /// [`SpeculativeArchInput::dsa_cp`] chunks and prices their
    /// communication. `None` (every other model) rejects them.
    fn dsa_context_parallel(&self) -> Option<DsaCpFacts> {
        None
    }

    /// One attention DP rank's DSA attention time over every DSA layer, in
    /// ms, for its own `prefill_chunk_pairs`, the context-parallel
    /// `segments` it runs (always prefills, never short-append decodes) and
    /// decode requests at `decode_kv_lens` (each presenting the verify
    /// width), priced by the model's own DSA attention. Only a model with
    /// [`Self::dsa_context_parallel`] answers; a load-aware CP split reads it.
    fn dsa_rank_time_ms(
        &self,
        _prefill_chunk_pairs: &[(u32, u32)],
        _segments: &[(u32, u32)],
        _decode_kv_lens: &[u32],
    ) -> f64 {
        unreachable!("dsa_rank_time_ms needs a DSA context-parallel model")
    }

    /// Whether the drafter's prefix lookup prunes the last matching block
    /// (`SpeculativeConfig.use_eagle_block_drop`). Every drafter modelled here
    /// reads target hidden states (vLLM `use_eagle()`: EAGLE, MTP, DFlash);
    /// return false only for a drafter outside that set (ngram, suffix). Under
    /// checkpoint-aligned chunking the engine then caches a prompt's recurrent
    /// state one block before its last whole block, which moves where a chunk
    /// must stop. Only the chunk-end stop reads this; prefix-hit lengths do not
    /// yet drop the block. Inert for a layout without resumable recurrent state.
    fn prunes_last_prefix_block(&self) -> bool {
        true
    }
}

/// A model picked at run time by its selector (`programs`), for the
/// generic workers: one virtual call per iteration, none per slot. Every
/// method is forwarded, the defaulted ones too: a new trait method must be
/// added here (clippy checks it), or the default would hide the model's.
#[deny(clippy::missing_trait_methods)]
impl SpeculativeUnifiedModel for Arc<dyn SpeculativeUnifiedModel> {
    fn check_input(&self, batch: &SpeculativeArchInput) -> Result<(), String> {
        (**self).check_input(batch)
    }
    fn eval_speculative_iter(
        &self,
        batch: &SpeculativeArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
    ) -> LeafMetrics {
        (**self).eval_speculative_iter(batch, slots, scratch)
    }
    fn eval_speculative_iter_with_inputs(
        &self,
        batch: &SpeculativeArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>,
    ) -> LeafMetrics {
        (**self).eval_speculative_iter_with_inputs(batch, slots, scratch, inputs)
    }
    fn cost_log_manifest(&self) -> CostManifest {
        (**self).cost_log_manifest()
    }
    fn kv_cache_layout(&self) -> KvCacheLayout {
        (**self).kv_cache_layout()
    }
    fn handoff_receiver_layout(&self) -> KvCacheLayout {
        (**self).handoff_receiver_layout()
    }
    fn kv_host_offload(&self) -> Option<KvHostOffload> {
        (**self).kv_host_offload()
    }
    fn weight_layout(&self) -> Option<WeightLayout> {
        (**self).weight_layout()
    }
    fn max_model_len(&self) -> u32 {
        (**self).max_model_len()
    }
    fn gpus_per_replica(&self) -> u16 {
        (**self).gpus_per_replica()
    }
    fn num_attn_dp_groups(&self) -> u16 {
        (**self).num_attn_dp_groups()
    }
    fn num_attn_shards(&self) -> u16 {
        (**self).num_attn_shards()
    }
    fn drafting_slots_per_request(&self) -> u32 {
        (**self).drafting_slots_per_request()
    }
    fn max_running_requests(&self) -> Option<u32> {
        (**self).max_running_requests()
    }
    fn dsa_context_parallel(&self) -> Option<DsaCpFacts> {
        (**self).dsa_context_parallel()
    }
    fn dsa_rank_time_ms(
        &self,
        prefill_chunk_pairs: &[(u32, u32)],
        segments: &[(u32, u32)],
        decode_kv_lens: &[u32],
    ) -> f64 {
        (**self).dsa_rank_time_ms(prefill_chunk_pairs, segments, decode_kv_lens)
    }
    fn prunes_last_prefix_block(&self) -> bool {
        (**self).prunes_last_prefix_block()
    }
}

#[cfg(test)]
mod speculative_arch_input_tests {
    use crate::{SpeculativeArchGroupInput, SpeculativeDecodeInput};

    #[test]
    fn request_count_counts_requests_not_verify_rows() {
        // The defect this catches: recovering request count from `decode_tokens`
        // or from a flat KV-length vector. Two decode requests present twelve
        // query rows at k=5, and the group holds three requests, not thirteen.
        let mut group = SpeculativeArchGroupInput {
            batch_tokens: 15,
            prefill_tokens: 3,
            decode_tokens: 12,
            prefill_chunk_pairs: vec![(0, 3)],
            decode_requests: vec![
                SpeculativeDecodeInput {
                    kv_len: 64,
                    query_len: 6,
                    committed_rows: 6,
                },
                SpeculativeDecodeInput {
                    kv_len: 91,
                    query_len: 6,
                    committed_rows: 6,
                },
            ],
            total_kv_len: 155,
        };

        assert_eq!(group.request_count(), 3);

        group.clear();
        assert_eq!(group.request_count(), 0);
        assert_eq!(group.batch_tokens, 0);
        assert_eq!(group.decode_tokens, 0);
        assert!(group.decode_requests.capacity() >= 2);
    }
}

// ── layer-wise contract (AFD) ────────────────────────────────────────────────
//
// AFD (attention-FFN disaggregation) splits a model at the per-layer attn/ffn
// boundary into two independent worker pools: the attn pool computes only
// attention; the ffn pool computes qkv / o_proj / router / MoE. Each side is a
// separate model_arch implementing one of the two traits below. Unlike the
// iter-wise contract (one `eval_iter` over the whole iteration), these expose
// *per-layer* cost so the orchestrator can interleave attn-of-layer-N with
// ffn-of-layer-(N-1). See L4 design.md §4.1 (AFD-style trait formalization) + §7.
//
// Both traits use the same `(slots, scratch) -> LeafMetrics` compiled-CostTree
// protocol as `IterwiseUnifiedModel::eval_iter`: each cost method compiles its own
// small CostTree at build, then per call fills `slots` (cleared + resized to that
// group's slot count) and aggregates. `cost_log_manifest` exposes those per-section
// trees as a [`CostManifestDoc`] (one named section per cost group), so the
// section-aware `cost_log` writer can name each layer-wise row's slots. The
// `slot_input` capture (`*_with_inputs`) mirrors the iter-wise
// `eval_iter_with_inputs` shape: each section method has a sibling that also
// records per-leaf inputs (default clears + falls back to the non-capturing path).

/// Attn-side per-iteration input: one [`ArchGroupInput`] per attention DP shard.
/// The attn worker fans its attention out over these groups (`max` over shards).
/// This is the `groups` half of [`UnifiedArchInput`], with no ffn routing view.
#[derive(Clone, Debug, Default)]
pub struct AttnArchInput {
    pub groups: Vec<ArchGroupInput>,
}

/// Ffn-side per-iteration input. The ffn cost depends ONLY on per-DP-shard token
/// counts — qkv / o_proj fan out per shard (`Max`-ed across shards), and their
/// pooled total drives router / MoE / lm_head. So this carries just the counts,
/// NOT the attention-shaped [`ArchGroupInput`] (prefill chunks / decode KV lengths)
/// the attn side needs — the ffn never reads those. Routing distribution is also
/// not here: it is a build-time `RoutingDistribution` baked into the model at
/// `build_configs` (see `qwen3_moe_dp_attn_ep_ffn`).
///
/// `Deserialize` so this type doubles as the offline `timing-predict` ffn case:
/// the case→input lowering is the identity (the raw token counts ARE the input),
/// with no shorthand to expand. That is deliberate — the ffn case must NOT be
/// forced through the attention-shaped predict case the iter/attn sides share;
/// each arch owns the shape its cost actually reads. `deny_unknown_fields` keeps a
/// predicted ffn case from carrying stray attention vocabulary it would silently
/// drop.
#[derive(Clone, Debug, Default, serde::Deserialize, schema_derive::ParamStruct)]
#[serde(deny_unknown_fields)]
pub struct FfnArchInput {
    /// Tokens processed by each attention DP shard this forward pass (length =
    /// `num_dp_groups`). `Max`-fanned across shards for qkv / o_proj / home-reduce;
    /// summed for the router / MoE / lm_head total.
    pub tokens_per_group: Vec<u32>,
}

/// Attn-side layer-wise query face (AFD attn worker). Attention is the only
/// per-layer group on this side, so a single cost method. `&AttnArchInput` is
/// concrete (no `dyn`); L5 binds via `<M: AttnLayerwiseModel>`.
pub trait AttnLayerwiseModel: Send + Sync + 'static {
    fn num_layers(&self) -> u32;

    /// Independent attention DP shards (one KV partition state per shard). A
    /// single attn-TP group returns 1 (default); a DP-attention arch returns
    /// `ep_size / attn_tp`.
    fn num_attn_dp_groups(&self) -> u16 {
        1
    }

    /// GPUs one replica of the attn side spans (`attn_tp_size × num_attn_dp_groups`).
    fn gpus_per_replica(&self) -> u16;

    /// GPUs one attention shard spans (its attn-TP degree). Derived; L5/L6 only read.
    fn num_attn_shards(&self) -> u16 {
        (self.gpus_per_replica() / self.num_attn_dp_groups().max(1)).max(1)
    }

    /// The attention side's KV cache layout, summed over one attention shard.
    /// See [`IterwiseUnifiedModel::kv_cache_layout`].
    fn kv_cache_layout(&self) -> KvCacheLayout;

    /// Bytes the attn side emits per token to the ffn side after a layer's
    /// attention (the attention output, `q_dim · bpe`). The attn worker attaches
    /// `this × tokens` to its handoff; the ffn receiver reads it off the message —
    /// it never recomputes the size. Only the *outgoing* direction lives here.
    fn attn_to_ffn_bytes_per_token(&self) -> u64;

    /// Per-layer attention cost over the compiled CostTree: stream each leaf's
    /// [`LeafMetrics`] into `slots` (cleared + resized to this group's slot count),
    /// then aggregate. `.m.time_ms` is the attention compute time for `layer_idx`.
    /// Same buffer protocol as [`IterwiseUnifiedModel::eval_iter`].
    fn attn_cost(
        &self,
        layer_idx: usize,
        batch: &AttnArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
    ) -> LeafMetrics;

    /// Like [`Self::attn_cost`], but also captures each leaf's typed kernel input
    /// into `inputs` (slot-aligned, in visit order) for the `cost_log` `slot_input`
    /// column. The default clears `inputs` and falls back to the non-capturing path;
    /// the concrete model overrides it. Mirrors [`IterwiseUnifiedModel::eval_iter_with_inputs`].
    fn attn_cost_with_inputs(
        &self,
        layer_idx: usize,
        batch: &AttnArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>,
    ) -> LeafMetrics {
        inputs.clear();
        self.attn_cost(layer_idx, batch, slots, scratch)
    }

    /// The `cost_log` manifest: the attn side has one cost group, so a single
    /// `attn` section naming this shard's attention CostTree slots. Empty (default)
    /// means no compiled CostTree; the concrete model overrides it.
    fn cost_log_manifest(&self) -> CostManifestDoc {
        CostManifestDoc::empty()
    }
}

/// Ffn-side layer-wise query face (AFD ffn worker). Per layer there are two
/// groups — pre-attn (`qkv`) and post-attn (`o_proj` + router + MoE) — plus an
/// iteration prologue (embedding) and epilogue (final_norm + lm_head).
///
/// The Bridge / Bootstrap / Terminal fused-kernel split (L4 §4.1): the ffn side's
/// physical mid-layer kernel fuses post-attn-of-L with pre-attn-of-(L+1). The
/// split convention impls follow:
///   - `pre_attn_cost(0)`       = real qkv cost (layer-0 Bootstrap);
///   - `pre_attn_cost(L > 0)`   = [`LeafMetrics::ZERO`] (the fused Bridge bills
///                                pre(L+1) inside `post_attn_cost(L)`);
///   - `post_attn_cost(L < last)` bills post(L) **plus** the fused pre(L+1);
///   - `post_attn_cost(last)`     is post-only (Terminal).
///
/// So `Σ_L pre_attn + Σ_L post_attn` totals exactly one qkv + one o_proj + one MoE
/// per layer — the L4 §4.1 M_form_consistency the cost-consistency test guards.
pub trait FfnLayerwiseModel: Send + Sync + 'static {
    fn num_layers(&self) -> u32;

    /// GPUs one replica of the ffn side spans (`ep_size`).
    fn gpus_per_replica(&self) -> u16;

    /// Number of attention DP shards the ffn side pools. NOT a configurable knob:
    /// only `attn_tp_size` + `ep_size` are configured, and `build_configs` derives
    /// this as `ep_size / attn_tp_size` (with the `ep_size % attn_tp_size == 0`
    /// assert) and caches it — this accessor just exposes the resolved value. The
    /// ffn worker partitions its workload across this many groups before costing
    /// (post_norm + router + MoE home-reduce run replicated per shard on its own
    /// token slice — the `Max` fan-out that models DP load imbalance). L5 (the
    /// worker) owns the partition; L6 only hands over the total workload.
    fn num_dp_groups(&self) -> u16;

    /// Bytes the ffn side emits per token to the attn side (the QKV projection
    /// output, `(q_dim + 2·kv_dim) · bpe`). The ffn worker attaches `this × tokens`
    /// to its handoff; the attn receiver reads it off the message, never recomputes.
    /// Only the *outgoing* direction lives here.
    fn ffn_to_attn_bytes_per_token(&self) -> u64;

    /// Pre-attention (qkv) cost for `layer_idx`. Per the split convention, layer 0
    /// returns the real qkv cost and layers > 0 return [`LeafMetrics::ZERO`] (the
    /// fused pre(L+1) is billed inside `post_attn_cost(L)`).
    fn pre_attn_cost(
        &self,
        layer_idx: usize,
        batch: &FfnArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
    ) -> LeafMetrics;

    /// Post-attention cost for `layer_idx` (o_proj + post_norm + router + MoE);
    /// mid-layers additionally bill the fused pre-attn of `layer_idx + 1`, the last
    /// layer is post-only.
    fn post_attn_cost(
        &self,
        layer_idx: usize,
        batch: &FfnArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
    ) -> LeafMetrics;

    /// Once-per-iteration prologue before the layer loop (embedding).
    fn prologue_cost(
        &self,
        batch: &FfnArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
    ) -> LeafMetrics;

    /// Once-per-iteration epilogue after the layer loop (final_norm + lm_head).
    fn epilogue_cost(
        &self,
        batch: &FfnArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
    ) -> LeafMetrics;

    // ── `*_with_inputs` siblings ──────────────────────────────────────────────
    // Each mirrors the matching cost method but also records per-leaf inputs into
    // `inputs` (slot-aligned) for the `cost_log` `slot_input` column. The defaults
    // clear `inputs` and fall back to the non-capturing path; the concrete model
    // overrides them. Same shape as [`IterwiseUnifiedModel::eval_iter_with_inputs`].

    fn pre_attn_cost_with_inputs(
        &self,
        layer_idx: usize,
        batch: &FfnArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>,
    ) -> LeafMetrics {
        inputs.clear();
        self.pre_attn_cost(layer_idx, batch, slots, scratch)
    }

    fn post_attn_cost_with_inputs(
        &self,
        layer_idx: usize,
        batch: &FfnArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>,
    ) -> LeafMetrics {
        inputs.clear();
        self.post_attn_cost(layer_idx, batch, slots, scratch)
    }

    fn prologue_cost_with_inputs(
        &self,
        batch: &FfnArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>,
    ) -> LeafMetrics {
        inputs.clear();
        self.prologue_cost(batch, slots, scratch)
    }

    fn epilogue_cost_with_inputs(
        &self,
        batch: &FfnArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>,
    ) -> LeafMetrics {
        inputs.clear();
        self.epilogue_cost(batch, slots, scratch)
    }

    /// The `cost_log` manifest: the ffn side has several distinct cost groups
    /// (different CostTrees / slot sets), so one section each — `prologue`,
    /// `pre_attn`, `post_attn`, `epilogue`. A `cost_log` row's `section` field
    /// selects which section names its slots. Empty (default) means no compiled
    /// CostTree; the concrete model overrides it.
    fn cost_log_manifest(&self) -> CostManifestDoc {
        CostManifestDoc::empty()
    }
}
