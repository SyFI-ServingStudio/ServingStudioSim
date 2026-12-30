//! Worker (L5) config surface — the worker *selectors*, co-located with the L5
//! workers they pick (L5 design).
//!
//! Each selector is a serde tagged enum (`#[serde(tag = "type")]`), the symmetric
//! sibling of the arch selector. `whole_prompt` is wired for
//! `unified`; the AFD selectors are wired for `afd`. `chunked_prefill` is the
//! hard-capped whole-iteration lifecycle used when long prompts must be split
//! across iterations, and `speculative` is that same lifecycle driving a
//! target-verify decode engine; either also runs the decode pool of a `pd`
//! deployment, whose prefill pool runs `pipeline_chunked_prefill`.
//!
//! `#[derive(ProviderSchema)]` emits each selector's `SCHEMA` of `(tag, params)`
//! rows for the launcher; `schema::dump::list_params` aggregates them.

use anyhow::{ensure, Result};
use serde::Deserialize;

use schema_derive::{ParamStruct, ProviderSchema};

use common::Time;

use super::admission::{
    ForceSchedule, HitsFirst, LateBudget, LoadBudget, MicrobatchBudget, PendingOrderKind,
    PrefillSplit, ReadWait, ReadWaitPolicy, StartedOrder,
};
use super::kv::{
    KvOverhead, PartPadding, PrefixCacheConfig, PrefixCacheMode, PrefixCachePolicy,
    PrefixResumePoints, StateRetention, TierSpec, TierWrites, DRAM_TIER,
};
use super::types::WorkerConfig;

/// Batch-composition policy for the chunked-prefill worker. Closed set → serde
/// enum (kebab-case matches the historical CLI spelling).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BatchPolicy {
    Mix,
    SeparatePrefillPriority,
}

const BATCH_POLICY_CHOICES: [&str; 2] = ["mix", "separate-prefill-priority"];

/// Which event determines the next prefill opportunity. The aliases accept
/// the names used by the original PR without tying the rule to a framework.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PrefillScheduleMode {
    #[default]
    #[serde(alias = "vllm")]
    Periodic,
    #[serde(alias = "sglang")]
    AfterPrefill,
}

const PREFILL_SCHEDULE_MODES: [&str; 2] = ["periodic", "after-prefill"];

/// How a multi-partition worker places a fresh request on an attention DP
/// partition. See [`crate::worker::admission::LoadBalance`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DpPlacement {
    #[default]
    RoundRobin,
    VllmLeastLoaded,
    /// Pipeline head only (not vLLM, an idealization): no rank is chosen at
    /// arrival. Fresh requests wait in one shared queue; each formation
    /// offers them to the ranks in that queue's order, and a session's
    /// retained context (HBM and host tiers) moves to the rank that reads or
    /// admits its request at no cost (`admission/pipeline/shared_queue.rs`).
    LateBinding,
}

const DP_PLACEMENT_CHOICES: [&str; 2] = ["round-robin", "vllm-least-loaded"];
const PIPELINE_DP_PLACEMENT_CHOICES: [&str; 3] =
    ["round-robin", "vllm-least-loaded", "late-binding"];

/// Back-pass batching on a bounded-replay arch; see
/// [`crate::worker::shared::back_stash`]. `off` is the ordinary forward.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BackFlushKind {
    #[default]
    Off,
    EveryStep,
    Knee,
    Fixed,
}

const BACK_FLUSH_CHOICES: [&str; 4] = ["off", "every-step", "knee", "fixed"];

/// Which rows a prefill chunk leaves for the back pass.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BackRowsKind {
    #[default]
    VllmChunk,
    PromptTail,
    ChunkTail,
}

const BACK_ROWS_CHOICES: [&str; 3] = ["vllm-chunk", "prompt-tail", "chunk-tail"];

fn default_back_flush_k() -> u32 {
    16
}

fn default_retained_copy_pieces_per_block() -> u32 {
    1
}

/// The selector's back-batching fields as the worker's spec.
/// Rows one back pass may carry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BackCapKind {
    #[default]
    None,
    Knee,
}

const BACK_CAP_CHOICES: [&str; 2] = ["none", "knee"];

/// How a pipeline runs a back pass.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BackDispatchKind {
    #[default]
    Inline,
    VirtualStages,
}

const BACK_DISPATCH_CHOICES: [&str; 2] = ["inline", "virtual-stages"];

pub(crate) fn back_batching_spec(
    flush: BackFlushKind,
    k: u32,
    rows: BackRowsKind,
    cap: BackCapKind,
) -> Option<crate::worker::shared::back_stash::BackBatchingSpec> {
    use crate::worker::shared::back_stash::{BackBatchingSpec, BackCap, BackFlush, BackRows};
    let flush = match flush {
        BackFlushKind::Off => return None,
        BackFlushKind::EveryStep => BackFlush::EveryStep,
        BackFlushKind::Knee => BackFlush::Knee,
        BackFlushKind::Fixed => BackFlush::Fixed(k),
    };
    let rows = match rows {
        BackRowsKind::VllmChunk => BackRows::VllmChunk,
        BackRowsKind::PromptTail => BackRows::PromptTail,
        BackRowsKind::ChunkTail => BackRows::ChunkTail,
    };
    let cap = match cap {
        BackCapKind::None => BackCap::None,
        BackCapKind::Knee => BackCap::Knee,
    };
    Some(BackBatchingSpec { flush, rows, cap })
}

/// What a PD prefill pipeline does with a handed-off request's context once
/// the decode side's pull lands (`PipelineHeadMsg::ReleaseKv`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PdRelease {
    /// Keep the prompt's context as the session's retained prefix (HBM, then
    /// the host tiers), so the session's next round hits it here.
    #[default]
    Retain,
    /// Free it: the next round recomputes its prefix (or reads a tier copy
    /// written earlier).
    Drop,
}

const PD_RELEASE_CHOICES: [&str; 2] = ["retain", "drop"];

/// Where a `pd` deployment's decode sends each finished session round's
/// whole context (prompt and output KV, with the round-end state).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WritebackTarget {
    /// Nowhere: the decode frees it (the prefill keeps the prompt by
    /// `pd_release`).
    #[default]
    None,
    /// Back to the prefill pipeline that prefilled the round, into its DRAM
    /// tier, so the next round there hits its prompt and outputs.
    StickyPrefill,
}

const WRITEBACK_TARGET_CHOICES: [&str; 2] = ["none", "sticky-prefill"];

/// What a `writeback_target: sticky-prefill` write-back sends back to the
/// prefill pipeline that prefilled the round.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WritebackPayload {
    /// The round's whole context: every token's KV and the per-request state.
    #[default]
    Full,
    /// Only what the pipeline does not hold: the tokens past the session's
    /// longest copy still resident on the head (HBM's retained prefix or a
    /// host tier's entry), plus the per-request state, as an append-only
    /// cache (per-token KV) needs. With no copy resident, the whole context.
    /// Where it lands is unchanged.
    Delta,
}

const WRITEBACK_PAYLOAD_CHOICES: [&str; 2] = ["full", "delta"];

/// When a PD decode reserves a request's whole context on a rank before the
/// pipeline prefill ends (`pd_early_handoff`), relative to the microbatch
/// carrying its last prefill chunk. From the reservation on, the rank pulls
/// what the pipeline holds (all but that chunk) as soon as the microbatch is
/// formed, and the rest when the prefill ends; the pull lands then, so the
/// decode starts sooner after the first token, at the price of the
/// reservation held meanwhile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(try_from = "String")]
pub enum PdEarlyHandoff {
    /// When the request arrives at the prefill pool, before the pipeline
    /// holds any of it.
    Arrival,
    /// When stage 0 forms that microbatch.
    Formation,
    /// When stage `S` finishes it (`S` < depth - 1; the last stage's finish
    /// is the ordinary hand-off).
    AfterStage(u16),
}

impl TryFrom<String> for PdEarlyHandoff {
    type Error = String;

    fn try_from(name: String) -> Result<Self, Self::Error> {
        match name.as_str() {
            "arrival" => Ok(Self::Arrival),
            "formation" => Ok(Self::Formation),
            _ => name
                .strip_prefix("after-stage:")
                .and_then(|stage| stage.parse().ok())
                .map(Self::AfterStage)
                .ok_or_else(|| {
                    format!(
                        "pd_early_handoff must be `arrival`, `formation` or `after-stage:S`, \
                         got {name:?}"
                    )
                }),
        }
    }
}

/// When a PD decode worker is chosen for an early hand-off
/// (`pd_decode_select`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PdDecodeSelect {
    /// At the reservation (`pd_early_handoff`).
    #[default]
    Reserve,
    /// When the request arrives at the prefill pool.
    Arrival,
}

const PD_DECODE_SELECT_CHOICES: [&str; 2] = ["reserve", "arrival"];

/// Where the chunked-prefill worker may end a non-final prefill chunk of an
/// arch whose KV layout keeps a resumable recurrent state. A layout without
/// one has no checkpoint and always chunks plainly.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PrefillChunkAlignment {
    /// With prefix caching on, end every non-final chunk on the layout's
    /// engine block, as vLLM's Mamba `align` cache mode does
    /// (`Scheduler._mamba_block_aligned_split`).
    #[default]
    Checkpoint,
    /// `min(remaining prompt, token budget)`: no checkpoint alignment.
    Plain,
}

const PREFILL_CHUNK_ALIGNMENT_CHOICES: [&str; 2] = ["checkpoint", "plain"];

/// KV-capacity rule paired with chunked prefill. `FullFootprint` preserves the
/// historical no-retraction lifecycle. `BoundedFuture` uses an explicit
/// future-token estimate and therefore requires decode retraction.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum KvAdmissionPolicy {
    #[default]
    FullFootprint,
    BoundedFuture,
}

const KV_ADMISSION_POLICY_CHOICES: [&str; 2] = ["full-footprint", "bounded-future"];

/// Ordering used when the next physical decode allocation does not fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DecodeRetractionPolicy {
    /// SGLang: fewest emitted tokens first, requeued behind waiting requests.
    Length,
    /// vLLM FCFS: the most recently admitted request first, requeued ahead of
    /// every waiting request.
    Fcfs,
}

const DECODE_RETRACTION_POLICY_CHOICES: [&str; 2] = ["length", "fcfs"];

/// Fully resolved bounded-future scheduler constants. These are mechanics, not
/// calibrated performance values; the SGLang preset states its captured values
/// explicitly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundedFutureKvAdmissionConfig {
    pub page_size: u32,
    pub max_future_tokens: u32,
    pub initial_new_token_ratio: f64,
    pub minimum_new_token_ratio: f64,
    pub new_token_ratio_decay_steps: u32,
    pub retract_decode_steps: u32,
    pub retraction_policy: DecodeRetractionPolicy,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum KvAdmissionConfig {
    #[default]
    FullFootprint,
    BoundedFuture(BoundedFutureKvAdmissionConfig),
}

/// Selector-level KV admission settings for chunked-prefill and speculative workers.
///
/// This struct is flattened into the worker document to preserve the existing
/// YAML surface while keeping the policy and all of its dependent knobs one
/// typed unit from deserialization through deployment construction.
#[derive(Debug, Clone, Copy, Default, PartialEq, Deserialize, ParamStruct)]
pub struct KvAdmissionSpec {
    /// Capacity policy for waiting and running requests. Historical
    /// deployments omit it and retain full-footprint reservation.
    #[serde(default)]
    #[param(string, default = "full-footprint", choices = KV_ADMISSION_POLICY_CHOICES)]
    kv_admission_policy: KvAdmissionPolicy,
    /// Bounded-future only: physical KV allocation page size in tokens.
    #[serde(default)]
    kv_page_size: Option<u32>,
    /// Bounded-future only: cap on future output tokens charged per request.
    #[serde(default)]
    kv_max_future_tokens: Option<u32>,
    /// Bounded-future only: new-token ratio at scheduler start/reset.
    #[serde(default)]
    kv_initial_new_token_ratio: Option<f64>,
    /// Bounded-future only: floor reached after successful decode steps.
    #[serde(default)]
    kv_minimum_new_token_ratio: Option<f64>,
    /// Bounded-future only: successful decode steps from initial to floor.
    #[serde(default)]
    kv_new_token_ratio_decay_steps: Option<u32>,
    /// Bounded-future only: output-token horizon used after retraction.
    #[serde(default)]
    kv_retract_decode_steps: Option<u32>,
    /// Bounded-future only: which resident decode is retracted first.
    #[serde(default)]
    #[param(string, choices = DECODE_RETRACTION_POLICY_CHOICES)]
    decode_retraction_policy: Option<DecodeRetractionPolicy>,
}

impl KvAdmissionSpec {
    pub(crate) fn resolve(self) -> Result<KvAdmissionConfig> {
        let knobs_are_absent = self.kv_page_size.is_none()
            && self.kv_max_future_tokens.is_none()
            && self.kv_initial_new_token_ratio.is_none()
            && self.kv_minimum_new_token_ratio.is_none()
            && self.kv_new_token_ratio_decay_steps.is_none()
            && self.kv_retract_decode_steps.is_none()
            && self.decode_retraction_policy.is_none();
        if self.kv_admission_policy == KvAdmissionPolicy::FullFootprint {
            ensure!(
                knobs_are_absent,
                "full-footprint KV admission does not accept bounded-future knobs"
            );
            return Ok(KvAdmissionConfig::FullFootprint);
        }

        let config = BoundedFutureKvAdmissionConfig {
            page_size: self
                .kv_page_size
                .ok_or_else(|| anyhow::anyhow!("bounded-future requires kv_page_size"))?,
            max_future_tokens: self
                .kv_max_future_tokens
                .ok_or_else(|| anyhow::anyhow!("bounded-future requires kv_max_future_tokens"))?,
            initial_new_token_ratio: self.kv_initial_new_token_ratio.ok_or_else(|| {
                anyhow::anyhow!("bounded-future requires kv_initial_new_token_ratio")
            })?,
            minimum_new_token_ratio: self.kv_minimum_new_token_ratio.ok_or_else(|| {
                anyhow::anyhow!("bounded-future requires kv_minimum_new_token_ratio")
            })?,
            new_token_ratio_decay_steps: self.kv_new_token_ratio_decay_steps.ok_or_else(|| {
                anyhow::anyhow!("bounded-future requires kv_new_token_ratio_decay_steps")
            })?,
            retract_decode_steps: self.kv_retract_decode_steps.ok_or_else(|| {
                anyhow::anyhow!("bounded-future requires kv_retract_decode_steps")
            })?,
            retraction_policy: self.decode_retraction_policy.ok_or_else(|| {
                anyhow::anyhow!("bounded-future requires decode_retraction_policy")
            })?,
        };
        ensure!(
            config.page_size == 1,
            "bounded-future currently requires kv_page_size=1; larger pages need persistent allocated-length accounting"
        );
        ensure!(
            config.max_future_tokens > 0,
            "kv_max_future_tokens must be positive"
        );
        ensure!(
            config.initial_new_token_ratio.is_finite()
                && (0.0..=1.0).contains(&config.initial_new_token_ratio),
            "kv_initial_new_token_ratio must be finite and in [0, 1]"
        );
        ensure!(
            config.minimum_new_token_ratio.is_finite()
                && (0.0..=config.initial_new_token_ratio).contains(&config.minimum_new_token_ratio),
            "kv_minimum_new_token_ratio must be finite and in [0, initial]"
        );
        ensure!(
            config.new_token_ratio_decay_steps > 0,
            "kv_new_token_ratio_decay_steps must be positive"
        );
        ensure!(
            config.retract_decode_steps > 0,
            "kv_retract_decode_steps must be positive"
        );
        Ok(KvAdmissionConfig::BoundedFuture(config))
    }
}

const KV_OVERHEAD_CHOICES: [&str; 2] = ["vllm", "none"];
const PREFIX_RESUME_POINTS_CHOICES: [&str; 5] = [
    "prompt_end",
    "response_end",
    "prompt_and_response_end",
    "every_block",
    "context_end",
];

/// How a worker turns the arch's `KvCacheLayout` into charges: whether the
/// serving engine's own allocation counts, and where a finished request keeps
/// the state a later request resumes from. Flattened into every selector that
/// owns KV.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize, ParamStruct)]
pub struct KvAccountingSpec {
    /// `vllm` charges what vLLM allocates (padding, state copies, engine
    /// blocks, a sliding window's in-flight tokens) and resumes prefixes where
    /// vLLM does; `none` charges only what the model must keep, an upper bound
    /// on capacity and reuse.
    #[serde(default)]
    #[param(string, default = "vllm", choices = KV_OVERHEAD_CHOICES)]
    kv_overhead: KvOverhead,
    /// Where a finished request keeps sliding-window tails and recurrent state
    /// for a later request to resume from. Absent follows `kv_overhead`:
    /// `prompt_end` under `vllm`, `response_end` under `none`. `context_end`
    /// (not vLLM) keeps it at the unfloored context end only. A layout of
    /// per-token parts only resumes anywhere and ignores it.
    #[serde(default)]
    #[param(string, choices = PREFIX_RESUME_POINTS_CHOICES)]
    prefix_resume_points: Option<PrefixResumePoints>,
    /// Also keep that state at every multiple of this many tokens (a
    /// multiple of the layout's engine block).
    #[serde(default)]
    prefix_resume_interval: Option<u32>,
    /// Tokens one step may have in flight, which caps what admission charges
    /// a sliding window. Absent is two steps of `max_batch_tokens` (vLLM's
    /// async scheduling), or the whole prompt without a token budget.
    #[serde(default)]
    kv_max_in_flight_tokens: Option<u32>,
    /// Entry bytes of named layout parts, overriding `kv_overhead` for those
    /// parts only: `<part>=padded`, `<part>=unpadded`, or `<part>=<bytes per
    /// entry>` (an engine that packs a state differently). Every other
    /// `kv_overhead` rule stays. A name the arch's layout lacks is an error.
    #[serde(default)]
    kv_part_padding: Vec<String>,
    /// The engine block in tokens, overriding the one the arch derives (an
    /// engine with other pages than vLLM's). It drives per-token block
    /// rounding, resume-point flooring, the checkpoint chunk boundary and the
    /// null block; padded parts keep their declared bytes unless
    /// `kv_part_padding` names them. Absent keeps the arch's block.
    #[serde(default)]
    kv_block_tokens: Option<u32>,
}

impl KvAccountingSpec {
    /// Validate the knobs and set them on `config`.
    pub(crate) fn apply(&self, owner: &str, config: &mut WorkerConfig) -> Result<()> {
        ensure!(
            self.prefix_resume_interval != Some(0),
            "{owner}: prefix_resume_interval must be positive"
        );
        ensure!(
            self.kv_max_in_flight_tokens != Some(0),
            "{owner}: kv_max_in_flight_tokens must be positive"
        );
        ensure!(
            self.kv_block_tokens != Some(0),
            "{owner}: kv_block_tokens must be positive"
        );
        config.kv_overhead = self.kv_overhead;
        config.prefix_resume_points = self.prefix_resume_points;
        config.prefix_resume_interval = self.prefix_resume_interval;
        config.kv_max_in_flight_tokens = self.kv_max_in_flight_tokens;
        config.kv_block_tokens = self.kv_block_tokens;
        config.kv_part_padding = Vec::with_capacity(self.kv_part_padding.len());
        for value in &self.kv_part_padding {
            let padding: PartPadding = value
                .parse()
                .map_err(|error| anyhow::anyhow!("{owner}: kv_part_padding: {error:#}"))?;
            ensure!(
                config
                    .kv_part_padding
                    .iter()
                    .all(|named| named.part != padding.part),
                "{owner}: kv_part_padding names part `{}` twice",
                padding.part
            );
            config.kv_part_padding.push(padding);
        }
        Ok(())
    }
}

/// Which round-end recurrent states a retained context keeps. Flattened into
/// both chunked selectors; absent keeps the end state only.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, ParamStruct)]
pub struct StateRetentionSpec {
    /// Round-end states a retained context keeps: its end's and the latest
    /// earlier rounds', so a prompt ending inside the context resumes from
    /// the latest kept state at or before it. A context and its states are
    /// charged, kept and evicted as one. Above 1 needs `prefix_resume_points:
    /// context_end`. Not vLLM.
    #[serde(default = "one_state")]
    #[param(default = 1)]
    recurrent_state_checkpoints: u32,
    /// When > 0, a retained context keeps instead the latest handed-back
    /// decode's end, the latest pass's end, and this many anchors: the latest
    /// earlier pass ends of rounds (counted along the session's lineage) that
    /// are a multiple of `recurrent_state_anchor_stride`. Stride 2 records an
    /// anchor every other round, so the kept anchor is one to two rounds back
    /// at a constant state count. Needs `recurrent_state_checkpoints: 1`. Not
    /// vLLM.
    #[serde(default)]
    #[param(default = 0)]
    recurrent_state_anchors: u32,
    /// Round stride of `recurrent_state_anchors` (>= 1). Not vLLM.
    #[serde(default = "one_round")]
    #[param(default = 1)]
    recurrent_state_anchor_stride: u32,
    /// With `recurrent_state_anchors` and a host tier: an anchor, immutable
    /// once written, is written once, to the tier its context first lands in
    /// below HBM, and stays there. A read moves only the state its round
    /// resumes from (an anchor only when an inside round resumes from it,
    /// with the KV HBM's entry for the session still holds counted as
    /// resident); an exclusive DRAM keeps a read entry cut to its latest
    /// surviving anchor; a demotion does not rewrite an anchor (a tier
    /// evicting the context drops its anchors). Needs
    /// `recurrent_state_anchors` > 0. Not vLLM.
    #[serde(default)]
    #[param(default = false)]
    recurrent_state_anchors_in_place: bool,
}

const fn one_state() -> u32 {
    1
}

const fn one_round() -> u32 {
    1
}

impl Default for StateRetentionSpec {
    fn default() -> Self {
        Self {
            recurrent_state_checkpoints: one_state(),
            recurrent_state_anchors: 0,
            recurrent_state_anchor_stride: one_round(),
            recurrent_state_anchors_in_place: false,
        }
    }
}

impl StateRetentionSpec {
    /// Whether anchors stay in the tier they first land in.
    pub(crate) fn anchors_in_place(self, owner: &str) -> Result<bool> {
        ensure!(
            !self.recurrent_state_anchors_in_place || self.recurrent_state_anchors > 0,
            "{owner}: recurrent_state_anchors_in_place needs recurrent_state_anchors > 0"
        );
        Ok(self.recurrent_state_anchors_in_place)
    }

    /// The retention; at least one state, the end's.
    pub(crate) fn resolve(self, owner: &str) -> Result<StateRetention> {
        ensure!(
            self.recurrent_state_checkpoints >= 1,
            "{owner}: recurrent_state_checkpoints must be >= 1 (a context keeps its end state)"
        );
        if self.recurrent_state_anchors == 0 {
            return Ok(StateRetention::Latest {
                k: self.recurrent_state_checkpoints,
            });
        }
        ensure!(
            self.recurrent_state_checkpoints == 1 && self.recurrent_state_anchor_stride >= 1,
            "{owner}: recurrent_state_anchors needs recurrent_state_checkpoints: 1 and \
             recurrent_state_anchor_stride >= 1"
        );
        Ok(StateRetention::Anchors {
            count: self.recurrent_state_anchors,
            stride: self.recurrent_state_anchor_stride,
        })
    }
}

/// Host tiers behind a prefix cache: DRAM, then SSD, each per GPU. Flattened
/// into `pipeline_chunked_prefill` (one set per pipeline) and
/// `chunked_prefill` (one set per attention DP rank); every key absent is no
/// tier. A session request whose context is in a tier but not in HBM reads
/// it back when admission reaches it, as vLLM's KV connector does; the rest
/// is not vLLM.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize, ParamStruct)]
pub struct PrefixTierSpec {
    /// Host DRAM per GPU (GB; `0`: none).
    #[serde(default)]
    #[param(default = 0.0)]
    dram_tier_gb: f64,
    /// DRAM -> HBM read bandwidth per GPU (GB/s): a PCIe Gen5 x16 link.
    #[serde(default = "default_dram_tier_gb_per_s")]
    #[param(default = 50.0)]
    dram_tier_gb_per_s: f64,
    /// What DRAM is written: `every-context`, each finished context
    /// (write-through); `hbm-evictions`, only what the HBM prefix cache evicts
    /// or cannot keep, as what DRAM's entry for the session lacks (a victim
    /// tier); `hbm-evictions-exclusive`, the same, and a read moves the
    /// context back to HBM instead of copying it.
    #[serde(default)]
    #[param(string, default = "every-context", choices = DRAM_TIER_WRITES_CHOICES)]
    dram_tier_writes: DramTierWrites,
    /// Which context DRAM gives up first when it needs room, as
    /// `prefix_cache_policy` orders HBM's: `lru` and `fifo` by when it was
    /// last read or written and first stored there, `lfu` by reads (an
    /// exclusive tier's read takes the context out, so there `lfu` is
    /// `fifo`), `largest-first` by the room it takes.
    #[serde(default)]
    #[param(string, default = "lru", choices = PREFIX_CACHE_POLICY_CHOICES)]
    dram_tier_policy: PrefixCachePolicy,
    /// Local SSD behind DRAM per GPU (GB; `0`: none).
    #[serde(default)]
    #[param(default = 0.0)]
    ssd_tier_gb: f64,
    /// SSD -> HBM read bandwidth per GPU (GB/s): one Gen5 NVMe drive.
    #[serde(default = "default_ssd_tier_gb_per_s")]
    #[param(default = 10.0)]
    ssd_tier_gb_per_s: f64,
    /// What SSD is written: `every-context` (write-through) or
    /// `dram-evictions`, only what DRAM evicts or cannot hold (a victim tier;
    /// needs both tiers).
    #[serde(default)]
    #[param(string, default = "every-context", choices = SSD_TIER_WRITES_CHOICES)]
    ssd_tier_writes: SsdTierWrites,
    /// `dram_tier_policy` for the SSD.
    #[serde(default)]
    #[param(string, default = "lru", choices = PREFIX_CACHE_POLICY_CHOICES)]
    ssd_tier_policy: PrefixCachePolicy,
    /// Tiers store and read the stages' mean KV bytes, as if the stages held
    /// equal shares, instead of the most loaded stage's. HBM is unchanged. A
    /// what-if: vLLM's layer split leaves the stages unequal. Pipeline only.
    #[serde(default)]
    #[param(default = false)]
    prefix_tier_balanced_load: bool,
    /// Tiers store the model's per-token KV with each source once (no stage
    /// copies), spread evenly over the stages: the form balanced retention
    /// keeps in HBM (`balanced_retained_kv`), so a context leaves for the
    /// host as HBM holds it, and its read lands back in that form (the hit
    /// then pulls its copies as any retained hit). Not vLLM. Pipeline only;
    /// replaces `prefix_tier_balanced_load`.
    #[serde(default)]
    #[param(default = false)]
    prefix_tier_unique_bytes: bool,
    /// Start a read only while its tier's channel would begin it within this
    /// many ms; past that, `prefix_tier_read_wait_policy` decides. `0`: no
    /// bound. Needs a tier.
    #[serde(default)]
    #[param(default = 0.0)]
    prefix_tier_max_read_wait_ms: f64,
    /// With `prefix_tier_max_read_wait_ms`: `pass-over` leaves a request whose
    /// read would wait past the bound queued, holding nothing, and admits the
    /// ones behind it; `block` stops admission at it.
    #[serde(default)]
    #[param(string, default = "pass-over", choices = READ_WAIT_POLICY_CHOICES)]
    prefix_tier_read_wait_policy: ReadWaitPolicy,
    /// A session request whose declared prefix exceeds every context the run
    /// stored for its session began before the run: its context is read from
    /// the slowest tier, as a long-lived session's would be in steady state.
    /// For closed-loop traces that start sessions mid-life.
    #[serde(default)]
    #[param(default = false)]
    prefix_tier_warm_start: bool,
    /// Staged loading (not vLLM): reads go through loading areas of this
    /// fraction of HBM and, with an SSD behind DRAM, of DRAM, kept free for
    /// them. Before each admission pass, reads start in queue order while the
    /// area each lands in has room, and admission takes a request only once
    /// its read has landed. `0`: a read starts when admission reaches its
    /// request. In `[0, 0.5)`; needs a tier (a full-attention arch stages KV
    /// alone), and takes no read-wait bound.
    #[serde(default)]
    #[param(default = 0.0)]
    prefix_tier_loading_area: f64,
    /// Tiers store each recurrent state compressed by this ratio, rounded up,
    /// encoded and decoded by the host CPU (its time not modeled) while HBM
    /// keeps it whole: a state costs its stored size in tier capacity, writes
    /// and on the SSD channel, its decoded size on DRAM's channel and in
    /// HBM's loading area. Finite and >= 1; `1`: uncompressed. Not vLLM.
    #[serde(default = "default_tier_state_compression_ratio")]
    #[param(default = 1.0)]
    tier_state_compression_ratio: f64,
    /// A PD write-back landing (`writeback_target: sticky-prefill`) keeps
    /// the session's shorter copies in the host tiers instead of dropping
    /// them, so DRAM's later eviction of the session writes the SSD victim
    /// only what its copy lacks. `false`: the landing drops them.
    #[serde(default)]
    #[param(default = false)]
    prefix_tier_keep_prefix_copies: bool,
}

const fn default_dram_tier_gb_per_s() -> f64 {
    50.0
}

const fn default_ssd_tier_gb_per_s() -> f64 {
    10.0
}

const fn default_tier_state_compression_ratio() -> f64 {
    1.0
}

impl Default for PrefixTierSpec {
    fn default() -> Self {
        Self {
            dram_tier_gb: 0.0,
            dram_tier_gb_per_s: default_dram_tier_gb_per_s(),
            dram_tier_writes: DramTierWrites::default(),
            dram_tier_policy: PrefixCachePolicy::default(),
            ssd_tier_gb: 0.0,
            ssd_tier_gb_per_s: default_ssd_tier_gb_per_s(),
            ssd_tier_writes: SsdTierWrites::default(),
            ssd_tier_policy: PrefixCachePolicy::default(),
            prefix_tier_balanced_load: false,
            prefix_tier_unique_bytes: false,
            prefix_tier_max_read_wait_ms: 0.0,
            prefix_tier_read_wait_policy: ReadWaitPolicy::default(),
            prefix_tier_warm_start: false,
            prefix_tier_loading_area: 0.0,
            tier_state_compression_ratio: default_tier_state_compression_ratio(),
            prefix_tier_keep_prefix_copies: false,
        }
    }
}

impl PrefixTierSpec {
    /// Validate the tiers and set them on `config`.
    pub(crate) fn apply(self, owner: &str, config: &mut WorkerConfig) -> Result<()> {
        let (dram_gb, ssd_gb) = (self.dram_tier_gb, self.ssd_tier_gb);
        ensure!(
            self.dram_tier_writes == DramTierWrites::EveryContext || dram_gb > 0.0,
            "{owner}: dram_tier_writes: hbm-evictions(-exclusive) needs dram_tier_gb > 0"
        );
        ensure!(
            self.ssd_tier_writes == SsdTierWrites::EveryContext || (dram_gb > 0.0 && ssd_gb > 0.0),
            "{owner}: ssd_tier_writes: dram-evictions needs dram_tier_gb > 0 and ssd_tier_gb > 0"
        );
        let tier = |name: &'static str, gb: f64, gb_per_s: f64, writes, policy| -> Result<_> {
            ensure!(
                policy == PrefixCachePolicy::Lru || gb > 0.0,
                "{owner}: {name}_tier_policy needs {name}_tier_gb > 0"
            );
            ensure!(
                gb >= 0.0 && (gb == 0.0 || gb_per_s > 0.0),
                "{owner}: {name}_tier_gb must be >= 0 and its bandwidth positive"
            );
            Ok((gb > 0.0).then_some(TierSpec {
                name,
                capacity_gb: gb,
                read_gb_per_s: gb_per_s,
                writes,
                policy,
            }))
        };
        let dram_writes = match self.dram_tier_writes {
            DramTierWrites::EveryContext => TierWrites::EveryContext,
            DramTierWrites::HbmEvictions => TierWrites::Evictions,
            DramTierWrites::HbmEvictionsExclusive => TierWrites::EvictionsExclusive,
        };
        let ssd_writes = match self.ssd_tier_writes {
            SsdTierWrites::EveryContext => TierWrites::EveryContext,
            SsdTierWrites::DramEvictions => TierWrites::Evictions,
        };
        config.prefix_tiers = [
            tier(
                DRAM_TIER,
                dram_gb,
                self.dram_tier_gb_per_s,
                dram_writes,
                self.dram_tier_policy,
            )?,
            tier(
                "ssd",
                ssd_gb,
                self.ssd_tier_gb_per_s,
                ssd_writes,
                self.ssd_tier_policy,
            )?,
        ]
        .into_iter()
        .flatten()
        .collect();

        let ms = self.prefix_tier_max_read_wait_ms;
        ensure!(
            ms.is_finite() && ms >= 0.0,
            "{owner}: prefix_tier_max_read_wait_ms ({ms}) must be a finite value >= 0"
        );
        ensure!(
            self.prefix_tier_read_wait_policy == ReadWaitPolicy::PassOver || ms > 0.0,
            "{owner}: prefix_tier_read_wait_policy: block needs prefix_tier_max_read_wait_ms > 0"
        );
        ensure!(
            ms == 0.0 || !config.prefix_tiers.is_empty(),
            "{owner}: prefix_tier_max_read_wait_ms needs dram_tier_gb or ssd_tier_gb > 0"
        );
        config.prefix_tier_read_wait = (ms > 0.0).then(|| ReadWait {
            max: Time::from_ms(ms),
            policy: self.prefix_tier_read_wait_policy,
        });
        let area = self.prefix_tier_loading_area;
        ensure!(
            (0.0..0.5).contains(&area),
            "{owner}: prefix_tier_loading_area ({area}) must be in [0, 0.5)"
        );
        ensure!(
            area == 0.0 || !config.prefix_tiers.is_empty(),
            "{owner}: prefix_tier_loading_area needs dram_tier_gb or ssd_tier_gb > 0"
        );
        ensure!(
            area == 0.0 || ms == 0.0,
            "{owner}: prefix_tier_max_read_wait_ms does not apply to staged reads \
             (prefix_tier_loading_area > 0)"
        );
        config.prefix_tier_loading_area = area;
        let ratio = self.tier_state_compression_ratio;
        ensure!(
            ratio.is_finite() && ratio >= 1.0,
            "{owner}: tier_state_compression_ratio ({ratio}) must be a finite ratio >= 1"
        );
        config.tier_state_compression_ratio = ratio;
        config.prefix_tier_keep_prefix_copies = self.prefix_tier_keep_prefix_copies;
        config.prefix_tier_balanced_load = self.prefix_tier_balanced_load;
        config.prefix_tier_unique_bytes = self.prefix_tier_unique_bytes;
        config.prefix_tier_warm_start = self.prefix_tier_warm_start;
        Ok(())
    }
}

/// What the DRAM tier is written (`dram_tier_writes`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DramTierWrites {
    /// Each finished context (write-through).
    #[default]
    EveryContext,
    /// What HBM evicts or cannot keep (HBM's victim tier).
    HbmEvictions,
    /// The same, and a read moves the context out of DRAM.
    HbmEvictionsExclusive,
}

const DRAM_TIER_WRITES_CHOICES: [&str; 3] =
    ["every-context", "hbm-evictions", "hbm-evictions-exclusive"];

/// What the SSD tier is written (`ssd_tier_writes`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SsdTierWrites {
    /// Each finished context (write-through).
    #[default]
    EveryContext,
    /// What DRAM evicts or cannot hold (DRAM's victim tier).
    DramEvictions,
}

const SSD_TIER_WRITES_CHOICES: [&str; 2] = ["every-context", "dram-evictions"];

const READ_WAIT_POLICY_CHOICES: [&str; 2] = ["pass-over", "block"];

/// How a pipeline head sizes each microbatch's prefill.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MicrobatchSplit {
    /// Take as much pending prefill as `max_batch_tokens` allows (vLLM).
    #[default]
    Greedy,
    /// Take one `pp_size`-th of the round: `clamp(ceil((pending + in-flight
    /// prefill tokens) / pp_size), min_microbatch_tokens, max_batch_tokens)`.
    Even,
}

const MICROBATCH_SPLIT_CHOICES: [&str; 2] = ["greedy", "even"];

/// How much prefill one batch takes: a pipeline microbatch, or one attention
/// DP rank's share of a `chunked_prefill` iteration. Flattened into both
/// chunked selectors; every key absent is vLLM's greedy fill.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, ParamStruct)]
pub struct MicrobatchBudgetSpec {
    /// `greedy` (vLLM) fills each microbatch's prefill up to
    /// `max_batch_tokens`; `even` (`pipeline_chunked_prefill` only) sizes it
    /// to one `pp_size`-th of the pending plus in-flight prefill, so a backlog
    /// spreads over the pipeline instead of one full microbatch followed by
    /// small ones. Not vLLM.
    #[serde(default)]
    #[param(string, default = "greedy", choices = MICROBATCH_SPLIT_CHOICES)]
    microbatch_split: MicrobatchSplit,
    /// Floor on the `even` target, in prefill tokens (`0`: none). Valid only
    /// with `microbatch_split: even`; never delays a microbatch.
    #[serde(default)]
    #[param(default = 0)]
    min_microbatch_tokens: u32,
    /// vLLM's `long_prefill_token_threshold`: the most prefill tokens one
    /// request takes per batch (`0`: no cap, vLLM's default).
    #[serde(default)]
    #[param(default = 0)]
    long_prefill_token_threshold: u32,
    /// Load-following budget floor (`0`: off, vLLM's fixed budget). The batch
    /// budget is this many tokens while the prefill backlog (queued and
    /// started prompts' tokens, and a pipeline's in-flight ones) is at most
    /// `load_budget_backlog_lo_tokens`, rising linearly to `max_batch_tokens`
    /// at `load_budget_backlog_hi_tokens`; both bounds are required when the
    /// floor is set. Each attention DP rank follows its own backlog. Not vLLM.
    #[serde(default)]
    #[param(default = 0)]
    load_budget_low_tokens: u32,
    /// With `load_budget_low_tokens`: every attention DP rank follows the
    /// mean backlog of all ranks instead of its own, so ranks that step in
    /// lockstep take equal prefill budgets. Not vLLM.
    #[serde(default)]
    #[param(default = false)]
    load_budget_shared: bool,
    #[serde(default)]
    #[param(default = 0)]
    load_budget_backlog_lo_tokens: u64,
    #[serde(default)]
    #[param(default = 0)]
    load_budget_backlog_hi_tokens: u64,
    /// Late-tier cap (`0`: off): the rules above work under this many tokens
    /// while no queued request is late (SquareCost's late tier, so it needs
    /// `square_lambda_per_s`), and under `max_batch_tokens` while one is. Per
    /// attention DP rank unless `late_budget_any_rank`. Not vLLM.
    #[serde(default)]
    #[param(default = 0)]
    late_budget_base_tokens: u32,
    /// `chunked_prefill` with the late-tier cap: a late request on any
    /// attention DP rank lifts every rank's cap. Not vLLM.
    #[serde(default)]
    #[param(default = false)]
    late_budget_any_rank: bool,
}

impl MicrobatchBudgetSpec {
    /// Validate the knobs against `max_batch_tokens`; an even split needs a
    /// pipeline.
    pub(crate) fn resolve(
        self,
        owner: &str,
        max_batch_tokens: u32,
        pipelined: bool,
    ) -> Result<MicrobatchBudget> {
        let split = match self.microbatch_split {
            MicrobatchSplit::Greedy => {
                ensure!(
                    self.min_microbatch_tokens == 0,
                    "{owner}: min_microbatch_tokens ({}) only applies with microbatch_split: \
                     even; greedy takes every pending token it can",
                    self.min_microbatch_tokens
                );
                PrefillSplit::Greedy
            }
            MicrobatchSplit::Even => {
                ensure!(
                    pipelined,
                    "{owner}: microbatch_split: even needs a pipeline (pipeline_chunked_prefill)"
                );
                ensure!(
                    self.min_microbatch_tokens <= max_batch_tokens,
                    "{owner}: min_microbatch_tokens ({}) must be <= max_batch_tokens \
                     ({max_batch_tokens})",
                    self.min_microbatch_tokens
                );
                PrefillSplit::Even {
                    min_tokens: self.min_microbatch_tokens,
                }
            }
        };
        ensure!(
            self.load_budget_low_tokens <= max_batch_tokens,
            "{owner}: load_budget_low_tokens ({}) must be <= max_batch_tokens \
             ({max_batch_tokens})",
            self.load_budget_low_tokens
        );
        let load = if self.load_budget_low_tokens == 0 {
            ensure!(
                self.load_budget_backlog_lo_tokens == 0 && self.load_budget_backlog_hi_tokens == 0,
                "{owner}: load_budget_backlog_*_tokens need load_budget_low_tokens"
            );
            None
        } else {
            ensure!(
                self.load_budget_backlog_lo_tokens < self.load_budget_backlog_hi_tokens,
                "{owner}: load_budget_low_tokens needs load_budget_backlog_lo_tokens < \
                 load_budget_backlog_hi_tokens, got {} and {}",
                self.load_budget_backlog_lo_tokens,
                self.load_budget_backlog_hi_tokens
            );
            Some(LoadBudget {
                low_tokens: self.load_budget_low_tokens,
                backlog_lo_tokens: self.load_budget_backlog_lo_tokens,
                backlog_hi_tokens: self.load_budget_backlog_hi_tokens,
            })
        };
        let late = if self.late_budget_base_tokens == 0 {
            ensure!(
                !self.late_budget_any_rank,
                "{owner}: late_budget_any_rank needs late_budget_base_tokens"
            );
            None
        } else {
            let floor = self.load_budget_low_tokens.max(self.min_microbatch_tokens);
            ensure!(
                floor <= self.late_budget_base_tokens
                    && self.late_budget_base_tokens < max_batch_tokens,
                "{owner}: late_budget_base_tokens ({}) must be in [{floor}, max_batch_tokens \
                 ({max_batch_tokens})), at least load_budget_low_tokens and \
                 min_microbatch_tokens",
                self.late_budget_base_tokens
            );
            ensure!(
                !(self.late_budget_any_rank && pipelined),
                "{owner}: late_budget_any_rank spans attention DP ranks; a pipeline head has one"
            );
            Some(LateBudget {
                base_tokens: self.late_budget_base_tokens,
                any_rank: self.late_budget_any_rank,
            })
        };
        Ok(MicrobatchBudget {
            split,
            long_prefill_token_threshold: (self.long_prefill_token_threshold > 0)
                .then_some(self.long_prefill_token_threshold),
            load,
            late,
            load_shared: self.load_budget_shared,
        })
    }
}

/// When a queued request is served before the rest of its queue. Flattened
/// into both chunked selectors.
#[derive(Debug, Clone, Copy, Default, PartialEq, Deserialize, ParamStruct)]
pub struct ForceScheduleSpec {
    /// Serve a request that has waited this many ms since arrival before the
    /// rest of its queue, so a shortest-first order cannot starve it (`0`:
    /// off); with `srpt`, overdue started prompts go first too. Per attention
    /// DP rank. Not vLLM.
    #[serde(default)]
    #[param(default = 0.0)]
    force_schedule_after_ms: f64,
    /// With `force_schedule_after_ms` and `srpt`: requests split by cost
    /// class. Those whose session's context is held (HBM or a tier), so they
    /// compute only their new tokens, go first (overdue ones oldest first,
    /// then shortest first); those that compute their context (a new session,
    /// an evicted one, a prompt ending inside its context) follow in the same
    /// order. Waiting behind recomputes cannot then turn a held context into
    /// one. Not vLLM.
    #[serde(default)]
    #[param(default = false)]
    force_schedule_hits_first: bool,
    /// With `force_schedule_hits_first`: split by cost class only while
    /// serving the overdue requests oldest first would evict some queued
    /// request's held context from every prefix tier holding it (its LRU
    /// distance to eviction against the prefill tokens those requests
    /// compute); otherwise oldest first. Without tiers nothing is at risk.
    /// Not vLLM.
    #[serde(default)]
    #[param(default = false)]
    force_schedule_hits_first_when_at_risk: bool,
}

impl ForceScheduleSpec {
    /// The bound and its class order, `None` when off. `srpt`: the started
    /// order is shortest remaining first, the only one that splits by class.
    pub(crate) fn resolve(self, owner: &str, srpt: bool) -> Result<Option<ForceSchedule>> {
        let ms = self.force_schedule_after_ms;
        ensure!(
            ms.is_finite() && ms >= 0.0,
            "{owner}: force_schedule_after_ms ({ms}) must be a finite value >= 0"
        );
        ensure!(
            !self.force_schedule_hits_first || (ms > 0.0 && srpt),
            "{owner}: force_schedule_hits_first needs force_schedule_after_ms > 0 and srpt"
        );
        ensure!(
            !self.force_schedule_hits_first_when_at_risk || self.force_schedule_hits_first,
            "{owner}: force_schedule_hits_first_when_at_risk needs force_schedule_hits_first"
        );
        let hits_first = match (
            self.force_schedule_hits_first,
            self.force_schedule_hits_first_when_at_risk,
        ) {
            (false, _) => HitsFirst::Off,
            (true, false) => HitsFirst::Always,
            (true, true) => HitsFirst::WhenAtRisk,
        };
        Ok((ms > 0.0).then(|| ForceSchedule {
            after: Time::from_ms(ms),
            hits_first,
        }))
    }
}

/// DSA context-parallel prefill knobs of the `speculative` selector
/// (`worker::admission::dsa_placement`). `dsa_cp: off` (the default) leaves
/// every chunk on its owner and reads none of the others, so one sweep can
/// hold the off point. Needs an arch compiled with
/// `dsa_context_parallel: true`. Not vLLM.
#[derive(Debug, Clone, Copy, Default, PartialEq, Deserialize, ParamStruct)]
pub struct DsaCpSpec {
    /// `off` or `cp8_waterfill`: a long chunk runs context-parallel over the
    /// 8 attention DP ranks in contiguous segments that level the ranks' DSA
    /// work (the decodes and DP chunks each already runs).
    #[serde(default)]
    #[param(string, default = "off", choices = DSA_CP_CHOICES)]
    dsa_cp: DsaCpKind,
    /// A chunk runs context-parallel only when its append exceeds this many
    /// tokens; required when on.
    #[serde(default)]
    dsa_cp_threshold_append: Option<u32>,
    /// Consecutive steps a small chunk (append at most the threshold) may be
    /// held back, in a step with no context-parallel chunk, to join a later
    /// one. 0 (default): small chunks run at once.
    #[serde(default)]
    #[param(default = 0)]
    dsa_cp_small_max_iterations: u32,
    /// Share of each rank's KV capacity only the DSA copies of
    /// context-parallel chunks may take (default 0): everything else is
    /// admitted below capacity minus the unused part.
    #[serde(default)]
    #[param(default = 0.0)]
    dsa_cp_copy_reserve: f64,
    /// `dsa` (default): only a chunk's DSA attention runs on the segments'
    /// ranks; `layer`: every sublayer does (rows, KDA with a state exchange,
    /// MoE tokens), the logits row staying with the owner. `layer` needs an
    /// arch compiled with `layer_context_parallel: true`.
    #[serde(default)]
    #[param(string, default = "dsa", choices = DSA_CP_SCOPE_CHOICES)]
    dsa_cp_scope: contract::DsaCpScope,
}

/// See [`DsaCpSpec::dsa_cp`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DsaCpKind {
    #[default]
    Off,
    Cp8Waterfill,
}

const DSA_CP_CHOICES: [&str; 2] = ["off", "cp8_waterfill"];
const DSA_CP_SCOPE_CHOICES: [&str; 2] = ["dsa", "layer"];

impl DsaCpSpec {
    /// The resolved knobs, `None` when off; `owner` names the worker in errors.
    pub(crate) fn resolve(
        &self,
        owner: &str,
    ) -> Result<Option<crate::worker::admission::DsaCpConfig>> {
        if self.dsa_cp == DsaCpKind::Off {
            return Ok(None);
        }
        let Some(threshold_append) = self.dsa_cp_threshold_append else {
            anyhow::bail!("{owner}: dsa_cp needs dsa_cp_threshold_append (tokens)");
        };
        let reserve = self.dsa_cp_copy_reserve;
        ensure!(
            (0.0..1.0).contains(&reserve),
            "{owner}: dsa_cp_copy_reserve {reserve} must be in [0, 1)"
        );
        Ok(Some(crate::worker::admission::DsaCpConfig {
            threshold_append,
            small_max_iterations: self.dsa_cp_small_max_iterations,
            copy_reserve_ppm: (reserve * 1e6).round() as u32,
            scope: self.dsa_cp_scope,
        }))
    }
}

/// What a pool takes as the decode side of a `pd` deployment. Flattened into
/// the selectors a decode pool runs; any other deployment refuses them.
#[derive(Debug, Clone, Default, PartialEq, Deserialize, ParamStruct)]
pub struct PdDecodeSpec {
    /// The most requests a rank decodes or pulls at once; a hand-off placed
    /// on a rank at the cap waits in its queue (its pull does not start) until
    /// a request leaves. The step's token budget and the engine's running cap
    /// bound it as well; unset: only they and KV capacity do.
    #[serde(default)]
    pub(crate) pd_decode_rank_cap: Option<u32>,
    /// How hand-offs wait for a rank before their pull. `rank-fifo` (default):
    /// placed on a rank on arrival, that rank's FIFO; `rank-backfill`: the
    /// same, but any queued hand-off that fits starts; `node-fifo`: one queue
    /// per decode worker, the head goes to the least-active rank it fits when
    /// one opens; `node-backfill`: one queue, each in turn to the least-active
    /// rank it fits.
    #[serde(default)]
    #[param(string, choices = crate::worker::admission::HANDOFF_QUEUE_CHOICES)]
    pub(crate) pd_handoff_queue: Option<crate::worker::admission::HandoffQueue>,
    /// Reserve each request's context on a decode rank before its prefill
    /// ends (see [`PdEarlyHandoff`]): `arrival`, `formation` or
    /// `after-stage:S`. Unset: at the prefill's end. Not vLLM.
    #[serde(default)]
    #[param(string)]
    pub(crate) pd_early_handoff: Option<PdEarlyHandoff>,
    /// With `pd_early_handoff`: when the decode worker is chosen.
    /// `reserve` (default): at the reservation; `arrival`: when the
    /// request arrives at the prefill pool (it then waits there for the
    /// reservation).
    #[serde(default)]
    #[param(string, choices = PD_DECODE_SELECT_CHOICES)]
    pub(crate) pd_decode_select: Option<PdDecodeSelect>,
}

/// Squared-lateness ranked prefill order (`prefill_rank.rs`). Flattened into
/// both chunked selectors; `square_lambda_per_s > 0` turns it on and replaces
/// `pending_order`, `srpt` and the force-schedule bound. Not vLLM.
#[derive(Debug, Clone, Default, PartialEq, Deserialize, ParamStruct)]
pub struct SquareCostSpec {
    /// Penalty per squared second a request's TTFT runs past its bound
    /// `max(square_d0_ms, square_k * isolated prefill time)` (`0`: off).
    #[serde(default)]
    #[param(default = 0.0)]
    square_lambda_per_s: f64,
    /// Floor of the bound (ms).
    #[serde(default)]
    #[param(default = 10000.0)]
    square_d0_ms: Option<f64>,
    /// Multiple of the isolated prefill time in the bound.
    #[serde(default)]
    #[param(default = 3.0)]
    square_k: Option<f64>,
    /// Prefill throughput of one rank (tokens/s) used for isolated and
    /// remaining prefill times.
    #[serde(default)]
    #[param(default = 0.0)]
    square_tokens_per_s: f64,
    /// Pad rule: a chunk that does not finish its request joins a step only
    /// when its delay weight exceeds the step's finishing count.
    #[serde(default)]
    #[param(default = false)]
    square_pad: bool,
}

impl SquareCostSpec {
    /// The rank, `None` when off.
    pub(crate) fn resolve(
        &self,
        owner: &str,
    ) -> Result<Option<crate::worker::admission::PrefillRank>> {
        let lambda = self.square_lambda_per_s;
        ensure!(
            lambda.is_finite() && lambda >= 0.0,
            "{owner}: square_lambda_per_s ({lambda}) must be a finite value >= 0"
        );
        if lambda == 0.0 {
            return Ok(None);
        }
        let d0_ms = self.square_d0_ms.unwrap_or(10_000.0);
        let k = self.square_k.unwrap_or(3.0);
        let mu = self.square_tokens_per_s;
        ensure!(
            d0_ms.is_finite() && d0_ms >= 0.0 && k.is_finite() && k >= 0.0,
            "{owner}: square_d0_ms ({d0_ms}) and square_k ({k}) must be finite values >= 0"
        );
        ensure!(
            mu.is_finite() && mu > 0.0,
            "{owner}: square_tokens_per_s ({mu}) must be > 0 when square_lambda_per_s is set"
        );
        Ok(Some(crate::worker::admission::PrefillRank::Square(
            crate::worker::admission::SquareCost {
                lambda_per_s: lambda,
                d0_s: d0_ms / 1e3,
                k,
                tokens_per_s: mu,
                pad: self.square_pad,
            },
        )))
    }
}

const PENDING_ORDER_CHOICES: [&str; 5] = [
    "session-start",
    "fifo",
    "shortest-job-first",
    "shortest-prefill-first",
    "longest-prefix-match",
];

/// serde fallback for the chunked selectors' `pending_order`: vLLM's FCFS.
const fn default_fifo_pending_order() -> PendingOrderKind {
    PendingOrderKind::Fifo
}

const PREFIX_CACHE_POLICY_CHOICES: [&str; 4] = ["lru", "fifo", "lfu", "largest-first"];
const PREFIX_CACHE_MODE_CHOICES: [&str; 2] = ["disabled", "opportunistic"];

// ── iter-wise contract (unified, pd) ────────────────────────────────────────

/// serde/param fallback for every worker selector's `gpu_time_multiplier`: 1.0
/// = no inter-kernel overhead (kernel-folded time IS the wall time), so presets
/// that omit the field keep their prior behavior. A worker scales the wall time
/// it advances the clock by as `kernel_time * gpu_time_multiplier` (≥ 1.0);
/// cost_log / manifest stay pre-scale (pure kernel), so the overhead surfaces as
/// a gap between iter/section slices in the trace, never inside a kernel slice.
fn default_gpu_time_multiplier() -> f64 {
    1.0
}

const fn default_prefill_schedule_interval() -> u32 {
    1
}

/// serde fallback for the speculative selector's `batch_policy`.
const fn default_batch_policy() -> BatchPolicy {
    BatchPolicy::Mix
}

/// Iteration-wise worker provider.
#[derive(Debug, Clone, Deserialize, ProviderSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum IterWorkerSel {
    /// Computes each prompt whole in one iteration, with one KV partition per
    /// attention-DP group of the model.
    WholePrompt {
        /// GPU memory for the worker (GB; primarily KV cache budget).
        #[param(default = 80.0)]
        attn_gpu_memory_gb: f64,
        /// How the arch's KV layout is charged; see [`KvAccountingSpec`].
        #[serde(flatten)]
        kv_accounting: KvAccountingSpec,
        /// GPU wall/kernel time multiplier (≥ 1.0); models inter-kernel overhead
        /// (see [`default_gpu_time_multiplier`]). cost_log stays pre-scale.
        #[serde(default = "default_gpu_time_multiplier")]
        #[param(default = 1.0)]
        gpu_time_multiplier: f64,
        /// Optional per-iteration token budget of each partition. When set, admission reserves the
        /// budget for the live decodes (1 tok/req) first, then admits whole
        /// prefills (in `pending_order`) until the
        /// remaining budget is exhausted; a single over-long prefill is still
        /// force-admitted when the group holds budget but nothing yet. None =
        /// unbounded (`u32::MAX` internally). (Distinct from
        /// `ChunkedPrefill::max_batch_tokens`, which is a hard cap that chunks
        /// prefills to fit; this budget is soft — one whole prefill may exceed it.)
        /// The model's kernels are measured up to this budget, so the iteration of a
        /// longer prompt is extrapolated (listed in `raw/lookup_warnings.json`).
        #[serde(default)]
        #[param(cache_key)]
        max_batch_tokens: Option<u32>,
        /// Maximum simultaneous running requests per attention DP rank, including
        /// all in-flight microbatches. Required when sizing per-request engine buffers.
        #[serde(default)]
        #[param(cache_key)]
        max_num_seqs: Option<u32>,
        /// Order in which queued requests are offered to the admission gates.
        #[serde(default)]
        #[param(string, default = "session-start", choices = PENDING_ORDER_CHOICES)]
        pending_order: PendingOrderKind,
        /// Whether completed-session KV may reuse currently idle attention KV.
        #[serde(default)]
        #[param(string, default = "opportunistic", choices = PREFIX_CACHE_MODE_CHOICES)]
        prefix_cache_mode: PrefixCacheMode,
        /// Victim policy used only when retained session KV is enabled.
        #[serde(default)]
        #[param(string, default = "lru", choices = PREFIX_CACHE_POLICY_CHOICES)]
        prefix_cache_policy: PrefixCachePolicy,
        /// Optional ceiling (GB) for retained session KV inside the same
        /// attention budget. None uses all dynamically available slack.
        #[serde(default)]
        prefix_cache_max_gpu_memory_gb: Option<f64>,
        /// Multiplier (≥ 1.0) for iterations that schedule any prefill tokens.
        /// See [`IterWorkerSel::ChunkedPrefill`]'s field of the same name.
        #[serde(default)]
        prefill_gpu_time_multiplier: Option<f64>,
    },
    ChunkedPrefill {
        /// GPU memory for the worker (GB; primarily KV cache budget).
        #[param(default = 80.0)]
        attn_gpu_memory_gb: f64,
        /// How the arch's KV layout is charged; see [`KvAccountingSpec`].
        #[serde(flatten)]
        kv_accounting: KvAccountingSpec,
        /// Chunked-prefill cap: max tokens per batch.
        #[param(cache_key)]
        max_batch_tokens: u32,
        /// Maximum simultaneous running requests per attention DP rank, including
        /// all in-flight microbatches. Required when sizing per-request engine buffers.
        #[serde(default, alias = "max_running_requests")]
        #[param(cache_key)]
        max_num_seqs: Option<u32>,
        /// How resident decode shares an iteration with chunked prefill.
        /// `mix` charges both to the same token budget. Under
        /// `separate-prefill-priority`, any runnable prefill makes that
        /// partition's iteration prefill-only; resident decode resumes when no
        /// prefill batch can run.
        #[param(string, default = "mix", choices = BATCH_POLICY_CHOICES)]
        batch_policy: BatchPolicy,
        /// Every Nth executed step in periodic mode, or N decode steps
        /// after a prefill batch in after-prefill mode.
        #[serde(default = "default_prefill_schedule_interval")]
        #[param(default = 1)]
        prefill_schedule_interval: u32,
        /// How the worker counts the interval, independent of batch_policy.
        #[serde(default)]
        #[param(string, default = "periodic", choices = PREFILL_SCHEDULE_MODES)]
        prefill_schedule_mode: PrefillScheduleMode,
        /// In after-prefill mode, a rank below this local decode count
        /// clears its countdown and admits prefill again.
        #[serde(default)]
        #[param(default = 0)]
        prefill_schedule_min_decodes: u32,
        /// Priority credit per scheduled prefill token while a fresh request
        /// waits under shortest-prefill-first. Zero disables aging.
        #[serde(default)]
        #[param(default = 0.0)]
        pending_order_aging: f64,
        /// KV capacity and decode-retraction policy, flattened for YAML
        /// compatibility but kept as one typed selector component.
        #[serde(flatten)]
        kv_admission: KvAdmissionSpec,
        /// GPU wall/kernel time multiplier (≥ 1.0); models inter-kernel overhead
        /// (see [`default_gpu_time_multiplier`]). cost_log stays pre-scale.
        #[serde(default = "default_gpu_time_multiplier")]
        #[param(default = 1.0)]
        gpu_time_multiplier: f64,
        /// Multiplier (≥ 1.0) for iterations that schedule any prefill tokens,
        /// replacing `gpu_time_multiplier` there. A calibration knob: an engine
        /// whose decode steps replay CUDA graphs but whose prefill runs eager
        /// pieces leaves the GPU idle only in prefill-bearing iterations, which
        /// one multiplier cannot express. None applies `gpu_time_multiplier` to
        /// every iteration.
        #[serde(default)]
        prefill_gpu_time_multiplier: Option<f64>,
        /// How new requests are spread across the arch's attention DP
        /// partitions when it has more than one (`num_attn_dp_groups`).
        /// `round-robin` rotates blindly; `vllm-least-loaded` is vLLM's DP load
        /// balancer (fewest waiting + running, waiting penalised under KV
        /// pressure). Retained-prefix affinity overrides either.
        #[serde(default)]
        #[param(string, default = "round-robin", choices = DP_PLACEMENT_CHOICES)]
        dp_placement: DpPlacement,
        /// Cross-stream heads (trace `prefix_from`) over attention DP ranks:
        /// absent is hard affinity to the rank holding the source session's
        /// context, as for a session's own; a value is soft: the head goes to
        /// the least-backlogged rank instead when the source rank's prefill
        /// backlog exceeds it by more than the shared prefix plus this many
        /// tokens, and recomputes the prefix there. Not vLLM.
        #[serde(default)]
        cross_prefix_affinity_slack_tokens: Option<u64>,
        /// Back-pass batching (bounded-replay archs only): `off`, `every-step`,
        /// `knee` (derived flush size), `fixed` (`back_flush_k` entries).
        #[serde(default)]
        #[param(string, default = "off", choices = BACK_FLUSH_CHOICES)]
        back_flush: BackFlushKind,
        /// Entries per back pass under `back_flush: fixed`.
        #[serde(default = "default_back_flush_k")]
        #[param(default = 16)]
        back_flush_k: u32,
        /// Rows a chunk leaves for the back pass (`window` = the arch's
        /// replay window): `vllm-chunk` (every chunk's last `min(q, window)`),
        /// `prompt-tail` (the prompt's last `window`, from its final chunk
        /// only) or `chunk-tail` (each chunk its share of the prompt's last
        /// `window`, at least one row: DeepInfer's YoCo compact truncation).
        #[serde(default)]
        #[param(string, default = "vllm-chunk", choices = BACK_ROWS_CHOICES)]
        back_rows: BackRowsKind,
        /// Rows one back pass may carry: `none` (all the flush releases) or
        /// `knee` (at most `R* = a / b` per group; the rest waits).
        #[serde(default)]
        #[param(string, default = "none", choices = BACK_CAP_CHOICES)]
        back_cap: BackCapKind,
        /// Archs whose KV layout keeps a resumable recurrent state only:
        /// `checkpoint` ends non-final prefill chunks on the layout's engine
        /// block (vLLM's Mamba `align` mode); `plain` chunks as
        /// `min(remaining, budget)`. Absent follows `kv_overhead`: `vllm`
        /// aligns, `none` does not.
        #[serde(default)]
        #[param(string, choices = PREFILL_CHUNK_ALIGNMENT_CHOICES)]
        prefill_chunk_alignment: Option<PrefillChunkAlignment>,
        /// Order of each attention DP rank's waiting queue. `fifo` is vLLM's
        /// FCFS; `shortest-prefill-first` offers the prompt with the fewest
        /// tokens to compute first (not vLLM). Started prompts keep priority
        /// either way unless `srpt`.
        #[serde(default = "default_fifo_pending_order")]
        #[param(string, default = "fifo", choices = PENDING_ORDER_CHOICES)]
        pending_order: PendingOrderKind,
        /// Shortest remaining prefill first across each rank's started and
        /// queued prompts (queue order should be `shortest-prefill-first`),
        /// instead of vLLM's started-first order. Not vLLM.
        #[serde(default)]
        #[param(default = false)]
        srpt: bool,
        /// Per-rank prefill budget; see [`MicrobatchBudgetSpec`].
        #[serde(flatten)]
        microbatch_budget: MicrobatchBudgetSpec,
        /// Per-rank force-schedule bound; see [`ForceScheduleSpec`].
        #[serde(flatten)]
        force_schedule: ForceScheduleSpec,
        /// Decode runs elsewhere: a request completes at its first token, and
        /// its decode hands the context back, every output but the last
        /// extending the prompt's context in its rank's HBM and tiers (a round
        /// then adds two round-end states). Sessions stay on their rank. Not
        /// vLLM.
        #[serde(default)]
        #[param(default = false)]
        external_decode: bool,
        /// Round-end states a retained context keeps; see
        /// [`StateRetentionSpec`].
        #[serde(flatten)]
        state_retention: StateRetentionSpec,
        /// Host tiers behind each attention DP rank's prefix cache, sessions
        /// sticky to their rank; see [`PrefixTierSpec`].
        #[serde(flatten)]
        prefix_tiers: PrefixTierSpec,
        /// Per-rank squared-lateness order; see [`SquareCostSpec`].
        #[serde(flatten)]
        square_cost: SquareCostSpec,
        /// What the pool takes as the decode side of a `pd` deployment; see
        /// [`PdDecodeSpec`].
        #[serde(flatten)]
        pd_decode: PdDecodeSpec,
    },
    /// Chunked prefill with a speculating decode engine: one verify pass per
    /// iteration submits `draft_tokens + 1` rows per resident decode, fewer for a
    /// request clipped at `max_model_len`, and retires the target's own token
    /// plus the leading run of accepted drafts.
    ///
    /// A separate selector from `chunked_prefill` rather than a flag on it: the
    /// arch must also be the speculative one (a different model type, not the
    /// ordinary one with a switch), and the pair is validated together.
    Speculative {
        /// GPU memory for the worker (GB; primarily KV cache budget).
        #[param(default = 80.0)]
        attn_gpu_memory_gb: f64,
        /// How the arch's KV layout is charged; see [`KvAccountingSpec`].
        #[serde(flatten)]
        kv_accounting: KvAccountingSpec,
        /// Chunked-prefill cap: max tokens per batch. Decode spends it in query
        /// rows, so a resident decode costs the whole verify width here, and
        /// every scheduled request also costs the arch's drafting slots
        /// (DFlash: `draft_tokens`; MTP: none).
        #[param(cache_key)]
        max_batch_tokens: u32,
        /// Maximum simultaneous running requests per attention DP rank, including
        /// all in-flight microbatches. Required when sizing per-request engine buffers.
        #[serde(default, alias = "max_running_requests")]
        #[param(cache_key)]
        max_num_seqs: Option<u32>,
        /// Candidate positions drafted per request per iteration. Must equal the
        /// arch selector's `draft_tokens`: it picks the profiled verify shape.
        #[param(default = 5, cache_key)]
        draft_tokens: u32,
        /// Seed for the per-iteration acceptance draws. None uses `0`; this
        /// selects which deterministic stream, not whether there is one.
        #[serde(default)]
        acceptance_seed: Option<u64>,
        /// How resident decode shares an iteration with chunked prefill. See
        /// [`IterWorkerSel::ChunkedPrefill`]. Defaults to mixed batches;
        /// separate-prefill-priority also works and defers resident decode
        /// while a prefill batch runs.
        #[serde(default = "default_batch_policy")]
        #[param(string, default = "mix", choices = BATCH_POLICY_CHOICES)]
        batch_policy: BatchPolicy,
        /// Every Nth executed step in periodic mode, or N decode steps
        /// after a prefill batch in after-prefill mode.
        #[serde(default = "default_prefill_schedule_interval")]
        #[param(default = 1)]
        prefill_schedule_interval: u32,
        /// How the worker counts the interval, independent of batch_policy.
        #[serde(default)]
        #[param(string, default = "periodic", choices = PREFILL_SCHEDULE_MODES)]
        prefill_schedule_mode: PrefillScheduleMode,
        /// In after-prefill mode, a rank below this local decode count
        /// clears its countdown and admits prefill again.
        #[serde(default)]
        #[param(default = 0)]
        prefill_schedule_min_decodes: u32,
        /// Priority credit per scheduled prefill token while a fresh request
        /// waits under shortest-prefill-first. Zero disables aging.
        #[serde(default)]
        #[param(default = 0.0)]
        pending_order_aging: f64,
        /// KV capacity and decode-retraction policy. See
        /// [`IterWorkerSel::ChunkedPrefill`]; bounded-future sizes each decode's
        /// next-step headroom at the verify width.
        #[serde(flatten)]
        kv_admission: KvAdmissionSpec,
        /// GPU wall/kernel time multiplier (≥ 1.0); models inter-kernel overhead
        /// (see [`default_gpu_time_multiplier`]). cost_log stays pre-scale.
        #[serde(default = "default_gpu_time_multiplier")]
        #[param(default = 1.0)]
        gpu_time_multiplier: f64,
        /// Multiplier (≥ 1.0) for iterations that schedule any prefill tokens.
        /// See [`IterWorkerSel::ChunkedPrefill`]'s field of the same name.
        #[serde(default)]
        prefill_gpu_time_multiplier: Option<f64>,
        /// Chunk-end alignment for archs whose KV layout keeps a resumable
        /// recurrent state. See [`IterWorkerSel::ChunkedPrefill`]'s field of the
        /// same name; the arch's drafter additionally decides whether the
        /// prompt's last checkpoint sits one block early.
        #[serde(default)]
        #[param(string, choices = PREFILL_CHUNK_ALIGNMENT_CHOICES)]
        prefill_chunk_alignment: Option<PrefillChunkAlignment>,
        /// How new requests spread across the arch's attention DP partitions.
        /// See [`IterWorkerSel::ChunkedPrefill`]'s field of the same name.
        #[serde(default)]
        #[param(string, default = "round-robin", choices = DP_PLACEMENT_CHOICES)]
        dp_placement: DpPlacement,
        /// Order of each attention DP rank's waiting queue. See
        /// [`IterWorkerSel::ChunkedPrefill`]'s field of the same name.
        #[serde(default = "default_fifo_pending_order")]
        #[param(string, default = "fifo", choices = PENDING_ORDER_CHOICES)]
        pending_order: PendingOrderKind,
        /// Shortest remaining prefill first. See
        /// [`IterWorkerSel::ChunkedPrefill`]'s field of the same name. Not vLLM.
        #[serde(default)]
        #[param(default = false)]
        srpt: bool,
        /// Per-rank prefill budget; see [`MicrobatchBudgetSpec`].
        #[serde(flatten)]
        microbatch_budget: MicrobatchBudgetSpec,
        /// Per-rank force-schedule bound; see [`ForceScheduleSpec`].
        #[serde(flatten)]
        force_schedule: ForceScheduleSpec,
        /// Decode runs elsewhere, as `chunked_prefill`'s `external_decode`: a
        /// request completes at its first token and its decode hands the
        /// context back to its rank's HBM and tiers. For prefill-only runs of
        /// a speculative arch (whose worker must be `speculative`). Not vLLM.
        #[serde(default)]
        #[param(default = false)]
        external_decode: bool,
        /// Round-end states a retained context keeps; see
        /// [`StateRetentionSpec`].
        #[serde(flatten)]
        state_retention: StateRetentionSpec,
        /// Host tiers behind each attention DP rank's prefix cache, sessions
        /// sticky to their rank; see [`PrefixTierSpec`].
        #[serde(flatten)]
        prefix_tiers: PrefixTierSpec,
        /// Per-rank squared-lateness order; see [`SquareCostSpec`].
        #[serde(flatten)]
        square_cost: SquareCostSpec,
        /// DSA context-parallel prefill; see [`DsaCpSpec`].
        #[serde(flatten)]
        dsa_cp: DsaCpSpec,
        /// What the pool takes as the decode side of a `pd` deployment; see
        /// [`PdDecodeSpec`].
        #[serde(flatten)]
        pd_decode: PdDecodeSpec,
    },
    /// Pipeline-parallel stage worker for the `pp` deployment: stage 0 admits
    /// requests and owns the pipeline's KV, later stages pull activations and
    /// compute. vLLM V1 chunked prefill under pipeline parallelism: a prompt's
    /// next chunk may be scheduled while its previous chunk is still on a later
    /// stage, and at most one microbatch per stage is in flight. A running
    /// request decodes one step at a time: its next step waits for the previous
    /// step's microbatch to leave the last stage.
    PipelineChunkedPrefill {
        /// GPU memory for each stage (GB; primarily KV cache budget). Every stage
        /// holds the same tokens, so the stage with the most KV bytes per token
        /// sets the pipeline's token capacity.
        #[param(default = 80.0)]
        attn_gpu_memory_gb: f64,
        /// How the arch's KV layout is charged; see [`KvAccountingSpec`].
        #[serde(flatten)]
        kv_accounting: KvAccountingSpec,
        /// Chunked-prefill cap: max tokens per microbatch.
        #[param(cache_key)]
        max_batch_tokens: u32,
        /// Maximum simultaneous running requests per attention DP rank, including
        /// all in-flight microbatches. Required when sizing per-request engine buffers.
        #[serde(default)]
        #[param(cache_key)]
        max_num_seqs: Option<u32>,
        /// GPU wall/kernel time multiplier (≥ 1.0); models inter-kernel overhead
        /// (see [`default_gpu_time_multiplier`]). cost_log stays pre-scale.
        #[serde(default = "default_gpu_time_multiplier")]
        #[param(default = 1.0)]
        gpu_time_multiplier: f64,
        /// Archs whose KV layout keeps a resumable recurrent state only:
        /// `checkpoint` ends non-final prefill chunks on the layout's engine
        /// block (vLLM's Mamba `align` mode); `plain` chunks as
        /// `min(remaining, budget)`. Absent follows `kv_overhead`: `vllm`
        /// aligns, `none` does not.
        #[serde(default)]
        #[param(string, choices = PREFILL_CHUNK_ALIGNMENT_CHOICES)]
        prefill_chunk_alignment: Option<PrefillChunkAlignment>,
        /// Cap each microbatch at `ceil(resident decodes / pp_size)` decodes so
        /// running requests split across the in-flight microbatches. Off is
        /// vLLM: every ready decode joins the next microbatch, so requests that
        /// become ready together stay in one microbatch.
        #[serde(default)]
        #[param(default = false)]
        balance_decode_microbatches: bool,
        /// Order in which queued fresh prompts are offered to the head. `fifo`
        /// is vLLM; `shortest-prefill-first` offers the prompt with the fewest
        /// tokens to compute first (not vLLM). Started prompts keep priority
        /// over fresh ones unless `srpt`.
        #[serde(default = "default_fifo_pending_order")]
        #[param(string, default = "fifo", choices = PENDING_ORDER_CHOICES)]
        pending_order: PendingOrderKind,
        /// Shortest remaining prefill first across started and queued prompts
        /// (queue order should be `shortest-prefill-first`), instead of vLLM's
        /// started-first order. Not vLLM.
        #[serde(default)]
        #[param(default = false)]
        srpt: bool,
        /// Microbatch prefill budget; see [`MicrobatchBudgetSpec`].
        #[serde(flatten)]
        microbatch_budget: MicrobatchBudgetSpec,
        /// Force-schedule bound, over queued and started prompts; see
        /// [`ForceScheduleSpec`].
        #[serde(flatten)]
        force_schedule: ForceScheduleSpec,
        /// Squared-lateness order; see [`SquareCostSpec`].
        #[serde(flatten)]
        square_cost: SquareCostSpec,
        /// Decode runs elsewhere: a request completes at its first token, and
        /// its decode hands the context back, every output but the last
        /// extending the prompt's context in HBM and in the tiers (a round
        /// then adds two round-end states). Not vLLM.
        #[serde(default)]
        #[param(default = false)]
        external_decode: bool,
        /// As the prefill pool of a `pd` deployment, what the pipeline does
        /// with a request's context once the decode side's pull lands:
        /// `retain` (default) keeps it as the session's retained prefix,
        /// `drop` frees it. Only a `pd` deployment reads it.
        #[serde(default)]
        #[param(string, choices = PD_RELEASE_CHOICES)]
        pd_release: Option<PdRelease>,
        /// As the prefill pool of a `pd` deployment, where the decode sends
        /// each finished session round's whole context: `none` (default)
        /// nowhere, `sticky-prefill` back to this pipeline's DRAM tier (see
        /// [`WritebackTarget`]). Only a `pd` deployment reads it.
        #[serde(default)]
        #[param(string, choices = WRITEBACK_TARGET_CHOICES)]
        writeback_target: Option<WritebackTarget>,
        /// With `writeback_target: sticky-prefill`, what the write-back
        /// sends: `full` (default) the whole context, `delta` only the tokens
        /// this pipeline does not still hold (see [`WritebackPayload`]). Only
        /// a `pd` deployment reads it.
        #[serde(default)]
        #[param(string, choices = WRITEBACK_PAYLOAD_CHOICES)]
        writeback_payload: Option<WritebackPayload>,
        /// Round-end states a retained context keeps; see
        /// [`StateRetentionSpec`].
        #[serde(flatten)]
        state_retention: StateRetentionSpec,
        /// Host tiers behind the prefix cache; see [`PrefixTierSpec`].
        #[serde(flatten)]
        prefix_tiers: PrefixTierSpec,
        /// Back-pass batching, as for `chunked_prefill`.
        #[serde(default)]
        #[param(string, default = "off", choices = BACK_FLUSH_CHOICES)]
        back_flush: BackFlushKind,
        #[serde(default = "default_back_flush_k")]
        #[param(default = 16)]
        back_flush_k: u32,
        #[serde(default)]
        #[param(string, default = "vllm-chunk", choices = BACK_ROWS_CHOICES)]
        back_rows: BackRowsKind,
        #[serde(default)]
        #[param(string, default = "none", choices = BACK_CAP_CHOICES)]
        back_cap: BackCapKind,
        /// Microbatches the head may keep in flight beyond the pipeline depth
        /// (vLLM async scheduling allows one more, `vllm/config/vllm.py`).
        #[serde(default)]
        #[param(default = 0)]
        extra_in_flight_microbatches: u16,
        /// How a back pass runs: `inline` (inside the stage steps of the
        /// front microbatch that flushes it) or `virtual-stages` (its own
        /// unit behind that front on every GPU; up to two units per stage in
        /// flight).
        #[serde(default)]
        #[param(string, default = "inline", choices = BACK_DISPATCH_CHOICES)]
        back_dispatch: BackDispatchKind,
        /// How new requests spread across a stage's attention DP ranks when
        /// the arch's stage has more than one (`num_attn_dp_groups`); each rank
        /// keeps its own queue, KV partition and microbatch budget. See
        /// [`IterWorkerSel::ChunkedPrefill`]'s field of the same name.
        /// `late-binding` (pipeline only, not vLLM) binds no request at
        /// arrival: see [`DpPlacement::LateBinding`].
        #[serde(default)]
        #[param(string, default = "round-robin", choices = PIPELINE_DP_PLACEMENT_CHOICES)]
        dp_placement: DpPlacement,
        /// Even rank split (not vLLM; needs `dp_placement: late-binding` and
        /// `microbatch_split: even`): every rank's prefill in a microbatch is
        /// cut to the least work any rank with work has, floored at
        /// `min_microbatch_tokens`. A stage runs as long as its busiest rank
        /// (EP synchronizes there), so the cut defers the busiest ranks'
        /// excess to the next microbatch.
        #[serde(default)]
        #[param(default = false)]
        dp_even_rank_split: bool,
        /// Balanced retention (not vLLM): a retained context is stored once
        /// over the stages, `1 / pp_size` of the model's per-token cache on
        /// each, instead of every stage keeping each KV source its layers read
        /// (copies of another stage's sources included). A hit pulls the
        /// copies back from the peer stages with the copy engine before the
        /// request's first chunk. Off: every stage keeps its copies.
        #[serde(default)]
        #[param(default = false)]
        balanced_retained_kv: bool,
        /// Retired: balanced retention's pull is priced by the measured
        /// `copy_engine_batch` L1 kernel (route `peer_pull`). Setting it is an
        /// error that says so.
        #[serde(default)]
        retained_copy_latency_us: Option<f64>,
        /// Retired with `retained_copy_latency_us`.
        #[serde(default)]
        retained_copy_us_per_piece: Option<f64>,
        /// Retired with `retained_copy_latency_us`.
        #[serde(default)]
        retained_copy_gb_per_s: Option<f64>,
        /// Contiguous pieces a stage pulls per engine block: how a stage's
        /// missing bytes of one block lie in its peers' memory, a layout fact of
        /// the (hypothetical) balanced store, not a measured constant. `1`: one
        /// contiguous run per block; the number of per-layer views a vLLM-style
        /// store would split it into otherwise.
        #[serde(default = "default_retained_copy_pieces_per_block")]
        #[param(default = 1)]
        retained_copy_pieces_per_block: u32,
    },
}

impl IterWorkerSel {
    pub(crate) fn max_num_seqs(&self) -> Option<u32> {
        match self {
            Self::WholePrompt { max_num_seqs, .. }
            | Self::ChunkedPrefill { max_num_seqs, .. }
            | Self::Speculative { max_num_seqs, .. }
            | Self::PipelineChunkedPrefill { max_num_seqs, .. } => *max_num_seqs,
        }
    }

    pub(crate) fn max_batch_tokens(&self) -> Option<u32> {
        match self {
            Self::WholePrompt {
                max_batch_tokens, ..
            } => *max_batch_tokens,
            Self::ChunkedPrefill {
                max_batch_tokens, ..
            }
            | Self::Speculative {
                max_batch_tokens, ..
            }
            | Self::PipelineChunkedPrefill {
                max_batch_tokens, ..
            } => Some(*max_batch_tokens),
        }
    }

    /// The selector's KV accounting knobs; every iteration-wise worker owns KV.
    pub(crate) fn kv_accounting(&self) -> KvAccountingSpec {
        match self {
            Self::WholePrompt { kv_accounting, .. }
            | Self::ChunkedPrefill { kv_accounting, .. }
            | Self::Speculative { kv_accounting, .. }
            | Self::PipelineChunkedPrefill { kv_accounting, .. } => kv_accounting.clone(),
        }
    }

    /// The selector's PD decode options, when a decode pool can run it.
    pub(crate) fn pd_decode(&self) -> Option<&PdDecodeSpec> {
        match self {
            Self::ChunkedPrefill { pd_decode, .. } | Self::Speculative { pd_decode, .. } => {
                Some(pd_decode)
            }
            Self::WholePrompt { .. } | Self::PipelineChunkedPrefill { .. } => None,
        }
    }

    /// A pipeline selector's balanced retention, its pull priced by the
    /// measured copy engine on `gpu_name`; `None` when off or for any other
    /// selector.
    pub(crate) fn balanced_retention(
        &self,
        owner: &str,
        gpu_name: &str,
        bridge: &kernel::PerfApiBridge,
    ) -> Result<Option<crate::worker::kv::BalancedRetentionSpec>> {
        let Self::PipelineChunkedPrefill {
            balanced_retained_kv,
            retained_copy_latency_us,
            retained_copy_us_per_piece,
            retained_copy_gb_per_s,
            retained_copy_pieces_per_block,
            ..
        } = self
        else {
            return Ok(None);
        };
        let retired: Vec<&str> = [
            ("retained_copy_latency_us", retained_copy_latency_us),
            ("retained_copy_us_per_piece", retained_copy_us_per_piece),
            ("retained_copy_gb_per_s", retained_copy_gb_per_s),
        ]
        .into_iter()
        .filter_map(|(name, value)| value.is_some().then_some(name))
        .collect();
        ensure!(
            retired.is_empty(),
            "{owner}: {} retired: balanced retention's pull is priced by the measured \
             copy_engine_batch kernel (route peer_pull, profiled per GPU in profile.db); \
             remove the key(s)",
            retired.join(", ")
        );
        if !*balanced_retained_kv {
            return Ok(None);
        }
        ensure!(
            *retained_copy_pieces_per_block > 0,
            "{owner}: retained_copy_pieces_per_block must be > 0"
        );
        Ok(Some(crate::worker::kv::BalancedRetentionSpec {
            copy: crate::worker::shared::copy_engine::CopyEngine::profiled(
                kernel::kernels::CopyRoute::PeerPull,
                gpu_name,
                bridge,
            )?,
            pieces_per_block: *retained_copy_pieces_per_block,
        }))
    }

    /// Validate a chunked selector's scheduling options and set them on
    /// `config`; every other selector keeps vLLM's scheduler.
    pub(crate) fn apply_chunked_scheduling(
        &self,
        owner: &str,
        config: &mut WorkerConfig,
    ) -> Result<()> {
        let (
            max_batch_tokens,
            srpt,
            microbatch_budget,
            force_schedule,
            state_retention,
            square_cost,
            pipelined,
        ) = match self {
            Self::ChunkedPrefill {
                max_batch_tokens,
                srpt,
                microbatch_budget,
                force_schedule,
                state_retention,
                square_cost,
                ..
            }
            | Self::Speculative {
                max_batch_tokens,
                srpt,
                microbatch_budget,
                force_schedule,
                state_retention,
                square_cost,
                ..
            } => (
                max_batch_tokens,
                srpt,
                microbatch_budget,
                force_schedule,
                state_retention,
                square_cost,
                false,
            ),
            Self::PipelineChunkedPrefill {
                max_batch_tokens,
                srpt,
                microbatch_budget,
                force_schedule,
                state_retention,
                square_cost,
                ..
            } => (
                max_batch_tokens,
                srpt,
                microbatch_budget,
                force_schedule,
                state_retention,
                square_cost,
                true,
            ),
            _ => return Ok(()),
        };
        config.microbatch_budget =
            microbatch_budget.resolve(owner, *max_batch_tokens, pipelined)?;
        if let Self::ChunkedPrefill {
            prefill_schedule_interval,
            prefill_schedule_mode,
            prefill_schedule_min_decodes,
            pending_order,
            pending_order_aging,
            ..
        }
        | Self::Speculative {
            prefill_schedule_interval,
            prefill_schedule_mode,
            prefill_schedule_min_decodes,
            pending_order,
            pending_order_aging,
            ..
        } = self
        {
            ensure!(
                *prefill_schedule_interval > 0,
                "{owner}: worker.prefill_schedule_interval must be at least 1"
            );
            ensure!(
                *prefill_schedule_min_decodes == 0
                    || *prefill_schedule_mode == PrefillScheduleMode::AfterPrefill,
                "{owner}: worker.prefill_schedule_min_decodes requires after-prefill"
            );
            ensure!(
                pending_order_aging.is_finite() && *pending_order_aging >= 0.0,
                "{owner}: worker.pending_order_aging must be finite and nonnegative"
            );
            ensure!(
                *pending_order_aging == 0.0
                    || *pending_order == PendingOrderKind::ShortestPrefillFirst,
                "{owner}: worker.pending_order_aging requires shortest-prefill-first"
            );
            config.prefill_schedule_interval = *prefill_schedule_interval;
            config.prefill_schedule_mode = *prefill_schedule_mode;
            config.prefill_schedule_min_decodes = *prefill_schedule_min_decodes;
            config.pending_order_aging = *pending_order_aging;
        }
        if let Self::Speculative { dsa_cp, .. } = self {
            config.dsa_cp = dsa_cp.resolve(owner)?;
        }
        config.started_order = if *srpt {
            StartedOrder::ShortestRemaining
        } else {
            StartedOrder::StartOrder
        };
        config.force_schedule = force_schedule.resolve(owner, *srpt)?;
        config.state_retention = state_retention.resolve(owner)?;
        config.recurrent_state_anchors_in_place = state_retention.anchors_in_place(owner)?;
        config.prefill_rank = square_cost.resolve(owner)?;
        ensure!(
            config.microbatch_budget.late.is_none()
                || matches!(
                    config.prefill_rank,
                    Some(crate::worker::admission::PrefillRank::Square(_))
                ),
            "{owner}: late_budget_base_tokens follows SquareCost's late tier; it needs \
             square_lambda_per_s > 0"
        );
        if config.prefill_rank.is_some() {
            ensure!(
                config.pending_order_aging == 0.0,
                "{owner}: square_lambda_per_s replaces the pending order and its aging"
            );
            ensure!(
                config.force_schedule.is_none(),
                "{owner}: square_lambda_per_s replaces force_schedule_after_ms; set one"
            );
            config.started_order = StartedOrder::Ranked;
        }
        Ok(())
    }

    /// The chunk alignment a chunked selector asks for; `None` follows the
    /// worker's `kv_overhead`.
    pub(crate) fn prefill_chunk_alignment(&self) -> Option<PrefillChunkAlignment> {
        match self {
            Self::ChunkedPrefill {
                prefill_chunk_alignment,
                ..
            }
            | Self::Speculative {
                prefill_chunk_alignment,
                ..
            }
            | Self::PipelineChunkedPrefill {
                prefill_chunk_alignment,
                ..
            } => *prefill_chunk_alignment,
            _ => None,
        }
    }
}

// ── layer-wise attn / ffn contract (afd) ────────────────────────────────────

#[derive(Debug, Clone, Deserialize, ProviderSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AttnWorkerSel {
    DisaggAttn {
        /// GPU memory for the attention worker (GB; KV cache budget).
        #[param(default = 80.0)]
        attn_gpu_memory_gb: f64,
        /// How the arch's KV layout is charged; see [`KvAccountingSpec`].
        #[serde(flatten)]
        kv_accounting: KvAccountingSpec,
        /// GPU wall/kernel time multiplier (≥ 1.0); models inter-kernel overhead
        /// (see [`default_gpu_time_multiplier`]). cost_log stays pre-scale.
        #[serde(default = "default_gpu_time_multiplier")]
        #[param(default = 1.0)]
        gpu_time_multiplier: f64,
        /// Whether completed-session KV may reuse idle attention-worker KV.
        #[serde(default)]
        #[param(string, default = "opportunistic", choices = PREFIX_CACHE_MODE_CHOICES)]
        prefix_cache_mode: PrefixCacheMode,
        /// Victim policy used only when retained session KV is enabled.
        #[serde(default)]
        #[param(string, default = "lru", choices = PREFIX_CACHE_POLICY_CHOICES)]
        prefix_cache_policy: PrefixCachePolicy,
        /// Optional retained-prefix ceiling (GB). None uses all dynamically
        /// available attention KV slack.
        #[serde(default)]
        prefix_cache_max_gpu_memory_gb: Option<f64>,
    },
}

#[derive(Debug, Clone, Deserialize, ProviderSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum FfnWorkerSel {
    DisaggFfn {
        /// GPU wall/kernel time multiplier (≥ 1.0); models inter-kernel overhead
        /// (see [`default_gpu_time_multiplier`]). cost_log stays pre-scale.
        #[serde(default = "default_gpu_time_multiplier")]
        #[param(default = 1.0)]
        gpu_time_multiplier: f64,
    },
}

/// Validate the selector-level knobs once and lower them into the runtime KV
/// contract shared by every attention-bearing worker family.
pub(crate) fn resolve_prefix_cache_config(
    owner: &str,
    mode: PrefixCacheMode,
    policy: PrefixCachePolicy,
    max_gpu_memory_gb: Option<f64>,
    attn_gpu_memory_gb: f64,
) -> Result<PrefixCacheConfig> {
    ensure!(
        attn_gpu_memory_gb.is_finite() && attn_gpu_memory_gb > 0.0,
        "{owner}: attn_gpu_memory_gb must be finite and > 0, got {attn_gpu_memory_gb}"
    );

    match mode {
        PrefixCacheMode::Disabled => {
            ensure!(
                max_gpu_memory_gb.is_none(),
                "{owner}: prefix_cache_max_gpu_memory_gb must be absent when prefix_cache_mode is disabled"
            );
            ensure!(
                policy == PrefixCachePolicy::Lru,
                "{owner}: prefix_cache_policy is only meaningful when prefix_cache_mode is opportunistic"
            );
            Ok(PrefixCacheConfig::Disabled)
        }
        PrefixCacheMode::Opportunistic => {
            if let Some(max_gpu_memory_gb) = max_gpu_memory_gb {
                ensure!(
                    max_gpu_memory_gb.is_finite()
                        && max_gpu_memory_gb > 0.0
                        && max_gpu_memory_gb <= attn_gpu_memory_gb,
                    "{owner}: prefix_cache_max_gpu_memory_gb must be finite, > 0, and <= \
                     attn_gpu_memory_gb ({attn_gpu_memory_gb}), got {max_gpu_memory_gb}"
                );
            }
            Ok(PrefixCacheConfig::Opportunistic {
                policy,
                max_retained_bytes: max_gpu_memory_gb.map(|memory_gb| (memory_gb * 1e9) as u64),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pd_early_handoff_names_a_trigger() {
        let parse = |name: &str| PdEarlyHandoff::try_from(name.to_string());
        assert_eq!(parse("arrival"), Ok(PdEarlyHandoff::Arrival));
        assert_eq!(parse("formation"), Ok(PdEarlyHandoff::Formation));
        assert_eq!(parse("after-stage:2"), Ok(PdEarlyHandoff::AfterStage(2)));
        for bad in ["after-stage:", "after-stage:x", "prefill-end"] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }

    /// Parse a chunked selector of `kind` with `max_batch_tokens` 8192 plus
    /// `keys`, and resolve its scheduling options.
    fn chunked_scheduling(kind: &str, keys: &str) -> Result<WorkerConfig> {
        let batch_policy = if kind == "chunked_prefill" {
            "batch_policy: mix\n"
        } else {
            ""
        };
        let worker: IterWorkerSel = serde_yaml::from_str(&format!(
            "type: {kind}\nattn_gpu_memory_gb: 80.0\nmax_batch_tokens: 8192\n{batch_policy}{keys}"
        ))
        .expect("parse chunked worker");
        let mut config = WorkerConfig::default();
        worker.apply_chunked_scheduling("t", &mut config)?;
        Ok(config)
    }

    #[test]
    fn prefill_schedule_interval_defaults_to_one_and_rejects_zero() {
        for (kind, keys) in [
            ("chunked_prefill", ""),
            ("speculative", "draft_tokens: 3\n"),
        ] {
            let resolve = |extra: &str| chunked_scheduling(kind, &format!("{keys}{extra}"));
            assert_eq!(resolve("").unwrap().prefill_schedule_interval, 1);
            assert_eq!(
                resolve("prefill_schedule_interval: 4")
                    .unwrap()
                    .prefill_schedule_interval,
                4
            );
            let err = resolve("prefill_schedule_interval: 0").err().unwrap();
            assert!(err.to_string().contains("prefill_schedule_interval"));
        }
    }

    #[test]
    fn prefill_rules_are_independent_of_batch_policy_and_preserve_old_names() {
        for (kind, keys) in [
            ("chunked_prefill", ""),
            ("speculative", "draft_tokens: 3\n"),
        ] {
            let resolve = |extra: &str| chunked_scheduling(kind, &format!("{keys}{extra}"));
            assert_eq!(
                resolve("").unwrap().prefill_schedule_mode,
                PrefillScheduleMode::Periodic
            );
            for mode in ["after-prefill", "sglang"] {
                let cfg = resolve(&format!(
                    "prefill_schedule_mode: {mode}\nprefill_schedule_interval: 2\n\
                     prefill_schedule_min_decodes: 3\npending_order: shortest-prefill-first\n\
                     pending_order_aging: 0.5"
                ))
                .unwrap();
                assert_eq!(cfg.prefill_schedule_mode, PrefillScheduleMode::AfterPrefill);
                assert_eq!(cfg.prefill_schedule_interval, 2);
                assert_eq!(cfg.prefill_schedule_min_decodes, 3);
                assert_eq!(cfg.pending_order_aging, 0.5);
            }
            assert!(resolve("prefill_schedule_min_decodes: 1").is_err());
            assert!(resolve("pending_order_aging: 1").is_err());
            for value in ["-1", ".nan", ".inf"] {
                assert!(resolve(&format!(
                    "pending_order: shortest-prefill-first\npending_order_aging: {value}"
                ))
                .is_err());
            }
            let yaml = format!(
                "type: {kind}\nattn_gpu_memory_gb: 80.0\nmax_batch_tokens: 8192\n\
                 batch_policy: mix\n{keys}max_running_requests: 12\n"
            );
            let sel: IterWorkerSel = serde_yaml::from_str(&yaml).unwrap();
            assert_eq!(sel.max_num_seqs(), Some(12));
            assert!(
                serde_yaml::from_str::<IterWorkerSel>(&format!("{yaml}max_num_seqs: 1")).is_err()
            );
        }
    }

    #[test]
    fn min_microbatch_tokens_requires_the_even_split() {
        let pipeline = |keys: &str| chunked_scheduling("pipeline_chunked_prefill", keys);
        let config = pipeline("").unwrap();
        assert_eq!(
            config.microbatch_budget,
            MicrobatchBudget::default(),
            "the default is vLLM's greedy fill"
        );
        assert_eq!(config.started_order, StartedOrder::StartOrder);
        assert_eq!(config.force_schedule, None);

        let error = pipeline("min_microbatch_tokens: 1024\n").unwrap_err();
        assert!(
            error
                .to_string()
                .contains("only applies with microbatch_split: even"),
            "{error}"
        );
        assert!(pipeline("microbatch_split: even\nmin_microbatch_tokens: 8193\n").is_err());
        assert_eq!(
            pipeline("microbatch_split: even\nmin_microbatch_tokens: 1024\n")
                .unwrap()
                .microbatch_budget
                .split,
            PrefillSplit::Even { min_tokens: 1024 }
        );
        // An even split sizes pipeline microbatches; a whole iteration has none.
        assert!(chunked_scheduling("chunked_prefill", "microbatch_split: even\n").is_err());
    }

    #[test]
    fn chunked_prefill_scheduler_options_default_to_vllm_and_validate() {
        let chunked = |keys: &str| chunked_scheduling("chunked_prefill", keys);
        let config = chunked("").unwrap();
        assert_eq!(config.microbatch_budget, MicrobatchBudget::default());
        assert_eq!(config.started_order, StartedOrder::StartOrder);
        assert_eq!(config.force_schedule, None);

        // The floor needs ordered bounds, the bounds need the floor, and the
        // floor cannot exceed the cap.
        let load = |low: u32, lo: u64, hi: u64| {
            chunked(&format!(
                "load_budget_low_tokens: {low}\nload_budget_backlog_lo_tokens: {lo}\n\
                 load_budget_backlog_hi_tokens: {hi}\n"
            ))
        };
        assert!(load(4096, 0, 0).is_err());
        assert!(load(4096, 3_000_000, 1_000_000).is_err());
        assert!(load(0, 1_000_000, 3_000_000).is_err());
        assert!(load(16384, 1_000_000, 3_000_000).is_err());
        assert_eq!(
            load(4096, 1_000_000, 3_000_000)
                .unwrap()
                .microbatch_budget
                .load
                .map(|budget| budget.target(2_000_000, 8192)),
            Some(6144)
        );

        let config = chunked(
            "pending_order: shortest-prefill-first\nsrpt: true\n\
             long_prefill_token_threshold: 4096\nforce_schedule_after_ms: 2500\n",
        )
        .unwrap();
        assert_eq!(config.started_order, StartedOrder::ShortestRemaining);
        assert_eq!(
            config.microbatch_budget.long_prefill_token_threshold,
            Some(4096)
        );
        assert_eq!(
            config.force_schedule,
            Some(ForceSchedule {
                after: Time::from_ms(2500.0),
                hits_first: HitsFirst::Off,
            })
        );
        assert!(chunked("force_schedule_after_ms: -1.0\n").is_err());

        // Hits first splits the srpt fill and the overdue queue: it needs both.
        let srpt_force = "pending_order: shortest-prefill-first\nsrpt: true\n\
                          force_schedule_after_ms: 2500\n";
        let order = |keys: &str| {
            chunked(&format!("{srpt_force}{keys}"))
                .map(|config| config.force_schedule.map(|schedule| schedule.hits_first))
        };
        assert_eq!(
            order("force_schedule_hits_first: true\n").unwrap(),
            Some(HitsFirst::Always)
        );
        assert_eq!(
            order(
                "force_schedule_hits_first: true\n\
                 force_schedule_hits_first_when_at_risk: true\n"
            )
            .unwrap(),
            Some(HitsFirst::WhenAtRisk)
        );
        assert!(order("force_schedule_hits_first_when_at_risk: true\n").is_err());
        assert!(chunked("srpt: true\nforce_schedule_hits_first: true\n").is_err());
        assert!(
            chunked("force_schedule_after_ms: 2500\nforce_schedule_hits_first: true\n").is_err()
        );
    }

    fn budget_spec(yaml: &str) -> MicrobatchBudgetSpec {
        serde_yaml::from_str(yaml).expect("parse budget spec")
    }

    #[test]
    fn a_late_budget_resolves_off_by_default_and_validates_its_base() {
        let off = budget_spec("{}").resolve("t", 32_768, true).unwrap();
        assert_eq!(off.late, None);
        let on = budget_spec("late_budget_base_tokens: 16384")
            .resolve("t", 32_768, true)
            .unwrap();
        assert_eq!(
            on.late,
            Some(LateBudget {
                base_tokens: 16_384,
                any_rank: false
            })
        );
        let any = budget_spec("{late_budget_base_tokens: 16384, late_budget_any_rank: true}");
        assert!(
            any.resolve("t", 32_768, false)
                .unwrap()
                .late
                .unwrap()
                .any_rank
        );
        // One partition per pipeline head: no rank to share with.
        assert!(any.resolve("t", 32_768, true).is_err());
        for bad in [
            "late_budget_base_tokens: 32768",
            "late_budget_any_rank: true",
            "{late_budget_base_tokens: 2000, load_budget_low_tokens: 2374, \
              load_budget_backlog_lo_tokens: 2374, load_budget_backlog_hi_tokens: 84500}",
        ] {
            assert!(
                budget_spec(bad).resolve("t", 32_768, false).is_err(),
                "{bad}"
            );
        }
    }

    #[test]
    fn selector_defaults_to_uncapped_opportunistic_prefix_reuse() {
        let worker: IterWorkerSel = serde_yaml::from_str(
            "type: whole_prompt\nattn_gpu_memory_gb: 80.0\ngpu_time_multiplier: 1.0\n",
        )
        .expect("parse whole_prompt worker");

        assert!(matches!(
            worker,
            IterWorkerSel::WholePrompt {
                prefix_cache_mode: PrefixCacheMode::Opportunistic,
                prefix_cache_policy: PrefixCachePolicy::Lru,
                prefix_cache_max_gpu_memory_gb: None,
                ..
            }
        ));
    }

    #[test]
    fn resolver_keeps_disabled_and_opportunistic_contracts_distinct() {
        assert_eq!(
            resolve_prefix_cache_config(
                "test",
                PrefixCacheMode::Disabled,
                PrefixCachePolicy::Lru,
                None,
                80.0,
            )
            .expect("disabled baseline is valid"),
            PrefixCacheConfig::Disabled
        );
        assert_eq!(
            resolve_prefix_cache_config(
                "test",
                PrefixCacheMode::Opportunistic,
                PrefixCachePolicy::Lfu,
                Some(12.5),
                80.0,
            )
            .expect("bounded opportunistic cache is valid"),
            PrefixCacheConfig::Opportunistic {
                policy: PrefixCachePolicy::Lfu,
                max_retained_bytes: Some(12_500_000_000),
            }
        );
    }

    #[test]
    fn resolver_rejects_dead_or_out_of_budget_knobs() {
        assert!(resolve_prefix_cache_config(
            "test",
            PrefixCacheMode::Disabled,
            PrefixCachePolicy::Lru,
            Some(1.0),
            80.0,
        )
        .is_err());
        assert!(resolve_prefix_cache_config(
            "test",
            PrefixCacheMode::Disabled,
            PrefixCachePolicy::Fifo,
            None,
            80.0,
        )
        .is_err());
        assert!(resolve_prefix_cache_config(
            "test",
            PrefixCacheMode::Opportunistic,
            PrefixCachePolicy::Lru,
            Some(81.0),
            80.0,
        )
        .is_err());
    }

    #[test]
    fn full_footprint_rejects_bounded_future_knobs() {
        assert!(KvAdmissionSpec {
            kv_page_size: Some(1),
            ..KvAdmissionSpec::default()
        }
        .resolve()
        .is_err());
    }

    #[test]
    fn bounded_future_requires_and_preserves_every_source_constant() {
        let spec = KvAdmissionSpec {
            kv_admission_policy: KvAdmissionPolicy::BoundedFuture,
            kv_page_size: Some(1),
            kv_max_future_tokens: Some(4_096),
            kv_initial_new_token_ratio: Some(0.7),
            kv_minimum_new_token_ratio: Some(0.098),
            kv_new_token_ratio_decay_steps: Some(600),
            kv_retract_decode_steps: Some(20),
            decode_retraction_policy: Some(DecodeRetractionPolicy::Length),
        };
        let resolved = spec
            .resolve()
            .expect("complete bounded-future policy should resolve");

        assert_eq!(
            resolved,
            KvAdmissionConfig::BoundedFuture(BoundedFutureKvAdmissionConfig {
                page_size: 1,
                max_future_tokens: 4_096,
                initial_new_token_ratio: 0.7,
                minimum_new_token_ratio: 0.098,
                new_token_ratio_decay_steps: 600,
                retract_decode_steps: 20,
                retraction_policy: DecodeRetractionPolicy::Length,
            })
        );
        assert!(KvAdmissionSpec {
            kv_retract_decode_steps: None,
            ..spec
        }
        .resolve()
        .is_err());
        assert!(KvAdmissionSpec {
            kv_page_size: Some(16),
            ..spec
        }
        .resolve()
        .is_err());
    }

    #[test]
    fn chunked_prefill_keeps_the_flat_kv_admission_yaml_contract() {
        let worker: IterWorkerSel = serde_yaml::from_str(
            "type: chunked_prefill\n\
             attn_gpu_memory_gb: 80.0\n\
             max_batch_tokens: 2048\n\
             batch_policy: separate-prefill-priority\n\
             kv_admission_policy: bounded-future\n\
             kv_page_size: 1\n\
             kv_max_future_tokens: 4096\n\
             kv_initial_new_token_ratio: 0.7\n\
             kv_minimum_new_token_ratio: 0.098\n\
             kv_new_token_ratio_decay_steps: 600\n\
             kv_retract_decode_steps: 20\n\
             decode_retraction_policy: length\n",
        )
        .expect("parse the established flat chunked-prefill YAML");

        let IterWorkerSel::ChunkedPrefill { kv_admission, .. } = worker else {
            panic!("expected chunked-prefill selector");
        };
        assert!(matches!(
            kv_admission.resolve(),
            Ok(KvAdmissionConfig::BoundedFuture(
                BoundedFutureKvAdmissionConfig {
                    page_size: 1,
                    max_future_tokens: 4_096,
                    initial_new_token_ratio: 0.7,
                    minimum_new_token_ratio: 0.098,
                    new_token_ratio_decay_steps: 600,
                    retract_decode_steps: 20,
                    retraction_policy: DecodeRetractionPolicy::Length,
                }
            ))
        ));
    }

    #[test]
    fn kv_part_padding_parses_each_part_once() {
        let apply = |keys: &str| {
            let worker: IterWorkerSel = serde_yaml::from_str(&format!(
                "type: pipeline_chunked_prefill\nattn_gpu_memory_gb: 80.0\n\
                 max_batch_tokens: 8192\n{keys}"
            ))
            .expect("parse pipeline worker");
            let mut config = WorkerConfig::default();
            worker
                .kv_accounting()
                .apply("t", &mut config)
                .map(|()| config)
        };
        assert!(apply("").unwrap().kv_part_padding.is_empty());
        let config = apply("kv_part_padding: [kda=unpadded, kpool_tail=0]\n").unwrap();
        assert_eq!(
            config.kv_part_padding,
            ["kda=unpadded", "kpool_tail=0"].map(|value| value.parse().unwrap())
        );
        let twice = apply("kv_part_padding: [kda=unpadded, kda=padded]\n").unwrap_err();
        assert!(twice.to_string().contains("twice"), "{twice}");
        assert!(apply("kv_part_padding: [kda]\n").is_err());
        assert_eq!(apply("").unwrap().kv_block_tokens, None);
        assert_eq!(
            apply("kv_block_tokens: 128\n").unwrap().kv_block_tokens,
            Some(128)
        );
        assert!(apply("kv_block_tokens: 0\n").is_err());
    }

    #[test]
    fn recurrent_state_checkpoints_keep_at_least_the_end_state() {
        let pipeline = |keys: &str| chunked_scheduling("pipeline_chunked_prefill", keys);
        assert_eq!(
            pipeline("").unwrap().state_retention,
            StateRetention::Latest { k: 1 }
        );
        assert_eq!(
            chunked_scheduling("chunked_prefill", "recurrent_state_checkpoints: 2\n")
                .unwrap()
                .state_retention,
            StateRetention::Latest { k: 2 }
        );
        assert!(pipeline("recurrent_state_checkpoints: 0\n").is_err());
        assert_eq!(
            pipeline("recurrent_state_anchors: 2\nrecurrent_state_anchor_stride: 2\n")
                .unwrap()
                .state_retention,
            StateRetention::Anchors {
                count: 2,
                stride: 2
            }
        );
        assert!(pipeline("recurrent_state_anchors: 1\nrecurrent_state_checkpoints: 2\n").is_err());
        assert!(
            pipeline("recurrent_state_anchors: 1\nrecurrent_state_anchor_stride: 0\n").is_err()
        );
        assert!(
            pipeline("recurrent_state_anchors: 1\nrecurrent_state_anchors_in_place: true\n")
                .unwrap()
                .recurrent_state_anchors_in_place
        );
        assert!(pipeline("recurrent_state_anchors_in_place: true\n").is_err());
    }

    fn prefix_tiers(keys: &str) -> Result<WorkerConfig> {
        let worker: IterWorkerSel = serde_yaml::from_str(&format!(
            "type: pipeline_chunked_prefill\nattn_gpu_memory_gb: 80.0\nmax_batch_tokens: 8192\n{keys}"
        ))
        .expect("parse pipeline worker");
        let IterWorkerSel::PipelineChunkedPrefill { prefix_tiers, .. } = worker else {
            panic!("expected pipeline_chunked_prefill");
        };
        let mut config = WorkerConfig::default();
        prefix_tiers.apply("t", &mut config)?;
        Ok(config)
    }

    #[test]
    fn tier_writes_build_the_victim_chain_and_need_their_tiers() {
        let writes = |keys: &str| -> Vec<(&'static str, TierWrites)> {
            prefix_tiers(keys)
                .unwrap()
                .prefix_tiers
                .iter()
                .map(|tier| (tier.name, tier.writes))
                .collect()
        };
        assert!(prefix_tiers("").unwrap().prefix_tiers.is_empty());
        let both = "dram_tier_gb: 50.0\nssd_tier_gb: 128.0\n";
        assert_eq!(
            writes(both),
            [
                ("dram", TierWrites::EveryContext),
                ("ssd", TierWrites::EveryContext)
            ]
        );
        assert_eq!(
            writes(&format!(
                "{both}dram_tier_writes: hbm-evictions\nssd_tier_writes: dram-evictions\n"
            )),
            [
                ("dram", TierWrites::Evictions),
                ("ssd", TierWrites::Evictions)
            ]
        );
        assert_eq!(
            writes("dram_tier_gb: 50.0\ndram_tier_writes: hbm-evictions-exclusive\n"),
            [("dram", TierWrites::EvictionsExclusive)]
        );
        assert_eq!(
            writes("ssd_tier_gb: 128.0\n"),
            [("ssd", TierWrites::EveryContext)]
        );
        let config = prefix_tiers(both).unwrap();
        assert_eq!(
            (
                config.prefix_tiers[0].read_gb_per_s,
                config.prefix_tiers[1].read_gb_per_s
            ),
            (50.0, 10.0)
        );
        // A victim tier needs the tier above it.
        assert!(prefix_tiers("dram_tier_writes: hbm-evictions\n").is_err());
        assert!(prefix_tiers("ssd_tier_gb: 128.0\nssd_tier_writes: dram-evictions\n").is_err());
        assert!(prefix_tiers("dram_tier_gb: -1.0\n").is_err());
        // Each tier takes its own policy, and only a tier that exists.
        let config = prefix_tiers(&format!("{both}ssd_tier_policy: largest-first\n")).unwrap();
        assert_eq!(
            [config.prefix_tiers[0].policy, config.prefix_tiers[1].policy],
            [PrefixCachePolicy::Lru, PrefixCachePolicy::LargestFirst]
        );
        assert!(prefix_tiers("ssd_tier_gb: 128.0\ndram_tier_policy: lfu\n").is_err());
        assert!(prefix_tiers("dram_tier_gb: 50.0\ndram_tier_gb_per_s: 0.0\n").is_err());
    }

    #[test]
    fn a_read_wait_bound_needs_a_tier_and_block_needs_a_bound() {
        let dram = "dram_tier_gb: 50.0\n";
        assert_eq!(prefix_tiers(dram).unwrap().prefix_tier_read_wait, None);
        assert_eq!(
            prefix_tiers(&format!("{dram}prefix_tier_max_read_wait_ms: 1000.0\n"))
                .unwrap()
                .prefix_tier_read_wait,
            Some(ReadWait {
                max: Time::from_ms(1000.0),
                policy: ReadWaitPolicy::PassOver,
            })
        );
        assert!(prefix_tiers("prefix_tier_max_read_wait_ms: 1000.0\n").is_err());
        assert!(prefix_tiers(&format!("{dram}prefix_tier_max_read_wait_ms: -1.0\n")).is_err());
        assert!(prefix_tiers(&format!("{dram}prefix_tier_read_wait_policy: block\n")).is_err());
        assert_eq!(
            prefix_tiers(&format!(
                "{dram}prefix_tier_max_read_wait_ms: 5.0\nprefix_tier_read_wait_policy: block\n"
            ))
            .unwrap()
            .prefix_tier_read_wait
            .map(|wait| wait.policy),
            Some(ReadWaitPolicy::Block)
        );
    }

    #[test]
    fn a_loading_area_is_a_fraction_below_half_that_needs_a_tier_and_no_read_wait() {
        let dram = "dram_tier_gb: 50.0\n";
        let area = |extra: &str| prefix_tiers(extra).map(|config| config.prefix_tier_loading_area);
        assert_eq!(area(dram).unwrap(), 0.0);
        assert_eq!(
            area(&format!("{dram}prefix_tier_loading_area: 0.1\n")).unwrap(),
            0.1
        );
        assert!(area(&format!("{dram}prefix_tier_loading_area: 0.5\n")).is_err());
        assert!(area(&format!("{dram}prefix_tier_loading_area: -0.1\n")).is_err());
        assert!(area("prefix_tier_loading_area: 0.1\n").is_err());
        assert!(area(&format!(
            "{dram}prefix_tier_loading_area: 0.1\nprefix_tier_max_read_wait_ms: 1000.0\n"
        ))
        .is_err());
    }

    #[test]
    fn a_tier_state_compression_ratio_is_finite_and_at_least_one() {
        let ratio =
            |extra: &str| prefix_tiers(extra).map(|config| config.tier_state_compression_ratio);
        assert_eq!(ratio("").unwrap(), 1.0);
        assert_eq!(ratio("tier_state_compression_ratio: 1.86\n").unwrap(), 1.86);
        assert!(ratio("tier_state_compression_ratio: 0.5\n").is_err());
        assert!(ratio("tier_state_compression_ratio: .inf\n").is_err());
    }

    /// The three copy constants are retired: setting any of them is an error
    /// that names them, also with balanced retention off; with it off and none
    /// set, there is no retention (the copy kernel is not built).
    #[test]
    fn retired_copy_constants_are_rejected() {
        let bridge = kernel::PerfApiBridge::structure_only();
        let retention = |keys: &str| {
            let worker: IterWorkerSel = serde_yaml::from_str(&format!(
                "type: pipeline_chunked_prefill\nattn_gpu_memory_gb: 80.0\n\
                 max_batch_tokens: 8192\n{keys}"
            ))
            .expect("parse pipeline worker");
            worker.balanced_retention("t", "NVIDIA B200", &bridge)
        };
        assert_eq!(retention("").unwrap(), None);
        for keys in [
            "balanced_retained_kv: true\nretained_copy_latency_us: 29.0\n",
            "retained_copy_us_per_piece: 0.8\nretained_copy_gb_per_s: 577.8\n",
        ] {
            let err = retention(keys).unwrap_err().to_string();
            assert!(err.contains("retired"), "{err}");
            assert!(err.contains("copy_engine_batch"), "{err}");
        }
        let err = retention("retained_copy_us_per_piece: 0.8\nretained_copy_gb_per_s: 577.8\n")
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("retained_copy_us_per_piece, retained_copy_gb_per_s"),
            "{err}"
        );
    }

    /// Catches a dsa_cp that turns on without its threshold, reads its knobs
    /// while off, or takes a reserve outside [0, 1).
    #[test]
    fn dsa_cp_resolves_only_when_on_and_needs_its_threshold() {
        let spec = |yaml: &str| {
            serde_yaml::from_str::<DsaCpSpec>(yaml)
                .unwrap()
                .resolve("w")
        };
        // Off ignores the other knobs, so a sweep can hold the off point.
        assert_eq!(
            spec("dsa_cp: off\ndsa_cp_threshold_append: 512").unwrap(),
            None
        );
        assert_eq!(spec("{}").unwrap(), None);
        assert!(spec("dsa_cp: cp8_waterfill").is_err());
        assert!(serde_yaml::from_str::<DsaCpSpec>("dsa_cp: cp8_even").is_err());
        let config = spec(
            "dsa_cp: cp8_waterfill\ndsa_cp_threshold_append: 1024\n\
             dsa_cp_small_max_iterations: 4\ndsa_cp_copy_reserve: 0.05\ndsa_cp_scope: layer",
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            config,
            crate::worker::admission::DsaCpConfig {
                threshold_append: 1024,
                small_max_iterations: 4,
                copy_reserve_ppm: 50_000,
                scope: contract::DsaCpScope::Layer,
            }
        );
        // The scope defaults to DSA only.
        let dsa = spec("dsa_cp: cp8_waterfill\ndsa_cp_threshold_append: 1")
            .unwrap()
            .unwrap();
        assert_eq!(dsa.scope, contract::DsaCpScope::Dsa);
        assert!(serde_yaml::from_str::<DsaCpSpec>("dsa_cp_scope: ffn").is_err());
        assert!(
            spec("dsa_cp: cp8_waterfill\ndsa_cp_threshold_append: 1\ndsa_cp_copy_reserve: 1.0")
                .is_err()
        );
    }

}
