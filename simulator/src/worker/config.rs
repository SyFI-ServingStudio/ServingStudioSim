//! Worker (L5) config surface — the worker *selectors*, co-located with the L5
//! workers they pick (L5 design).
//!
//! Each selector is a serde tagged enum (`#[serde(tag = "type")]`), the symmetric
//! sibling of the arch selector. `barebone` / `hp_unified` are wired for
//! `unified`; `pd_prefill` / `pd_decode` are wired for `pd`; the AFD selectors
//! are wired for `afd`. `chunked_prefill` is the hard-capped whole-iteration
//! lifecycle used when long prompts must be split across iterations, and
//! `speculative` is that same lifecycle driving a target-verify decode engine.
//!
//! `#[derive(ProviderSchema)]` emits each selector's `SCHEMA` of `(tag, params)`
//! rows for the launcher; `schema::dump::list_params` aggregates them.

use anyhow::{ensure, Context, Result};
use serde::Deserialize;

use schema_derive::{ParamStruct, ProviderSchema};

use crate::common::Time;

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
    /// Any prefill admit on any attention DP partition stops decode on every
    /// partition: one iteration is all prefill or all decode, as a
    /// phase-switched engine (TP-N prefill, DP decode) runs.
    SeparatePrefillGlobal,
}

impl BatchPolicy {
    /// Whether prefill and decode share an iteration.
    pub(crate) fn mixes(self) -> bool {
        self == Self::Mix
    }
}

const BATCH_POLICY_CHOICES: [&str; 3] = [
    "mix",
    "separate-prefill-priority",
    "separate-prefill-global",
];

/// How a multi-partition worker places a fresh request on an attention DP
/// partition. See [`crate::worker::admission::LoadBalance`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DpPlacement {
    #[default]
    RoundRobin,
    VllmLeastLoaded,
    /// Not vLLM: fewest context tokens decoding or arriving on the rank
    /// (see [`crate::worker::admission::LoadBalance::LeastKvTokens`]).
    LeastKvTokens,
}

const DP_PLACEMENT_CHOICES: [&str; 3] = ["round-robin", "vllm-least-loaded", "least-kv-tokens"];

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
    /// Back to the prefill pipeline that prefilled the round, which keeps it
    /// as the session's retained prefix, so the next round there hits its
    /// prompt and outputs.
    StickyPrefill,
    /// The prefill pipelines' shared DRAM pool (the deployment's
    /// `shared_pool`, which must be enabled), through the pipeline that
    /// prefilled the round; it supersedes the session's shorter copies on
    /// every pipeline, and the next round reads it from the pool wherever it
    /// is routed.
    SharedPool,
}

const WRITEBACK_TARGET_CHOICES: [&str; 3] = ["none", "sticky-prefill", "shared-pool"];

/// Where a `writeback_target: sticky-prefill` write-back lands on the
/// prefill pipeline that prefilled the round.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WritebackLanding {
    /// In HBM, as the session's retained prefix: the write-back waits for a
    /// share of HBM's loading area (or for its hold to fit), and the decode
    /// keeps its copy meanwhile.
    #[default]
    Hbm,
    /// In the host DRAM tier, as the RDMA write into host memory a real
    /// system issues: it starts at once and holds no HBM; DRAM makes room by
    /// its own LRU, its evictions going down the tier chain. The next round
    /// reads it back as any DRAM-resident prefix. Needs a DRAM tier.
    Dram,
}

const WRITEBACK_LANDING_CHOICES: [&str; 2] = ["hbm", "dram"];

/// What a `writeback_target: sticky-prefill` write-back sends back to the
/// prefill pipeline that prefilled the round.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WritebackPayload {
    /// The round's whole context (every token's KV and the per-request
    /// state): what a cache whose state is not append-only, such as a
    /// recurrent (KDA) state, needs back.
    #[default]
    Full,
    /// Only the tokens the pipeline does not hold: the context less the
    /// session's longest copy still resident on the head (HBM's retained
    /// prefix or a host tier's entry), plus the per-request state. For an
    /// append-only cache (MLA latent + indexer) the head then holds the
    /// whole round again. With no copy resident it falls back to the whole
    /// context. Where it lands is unchanged (`writeback_landing`).
    Delta,
}

const WRITEBACK_PAYLOAD_CHOICES: [&str; 2] = ["full", "delta"];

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
    /// request. In `[0, 0.5)`; needs a tier (full-attention archs stage KV alone), and
    /// takes no read-wait bound.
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
            ssd_tier_gb: 0.0,
            ssd_tier_gb_per_s: default_ssd_tier_gb_per_s(),
            ssd_tier_writes: SsdTierWrites::default(),
            prefix_tier_balanced_load: false,
            prefix_tier_unique_bytes: false,
            prefix_tier_max_read_wait_ms: 0.0,
            prefix_tier_read_wait_policy: ReadWaitPolicy::default(),
            prefix_tier_warm_start: false,
            prefix_tier_loading_area: 0.0,
            tier_state_compression_ratio: default_tier_state_compression_ratio(),
        }
    }
}

impl PrefixTierSpec {
    /// This spec with its DRAM tier the head's segment of a PD shared DRAM
    /// pool (`shared_pool`): `segment_gb` per GPU, written as `writes`, at
    /// this spec's own `dram_tier_gb_per_s` (the host link a private DRAM
    /// tier would use). Refuses a private DRAM tier: the pool replaces it.
    pub(crate) fn with_shared_dram(
        mut self,
        owner: &str,
        segment_gb: f64,
        writes: DramTierWrites,
    ) -> Result<Self> {
        ensure!(
            self.dram_tier_gb == 0.0,
            "{owner}: shared_pool replaces the prefill worker's DRAM tier; set dram_tier_gb: 0 \
             (got {})",
            self.dram_tier_gb
        );
        ensure!(
            segment_gb > 0.0,
            "{owner}: shared_pool.segment_gb must be positive"
        );
        self.dram_tier_gb = segment_gb;
        self.dram_tier_writes = writes;
        Ok(self)
    }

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
        let tier = |name: &'static str, gb: f64, gb_per_s: f64, writes| -> Result<_> {
            ensure!(
                gb >= 0.0 && (gb == 0.0 || gb_per_s > 0.0),
                "{owner}: {name}_tier_gb must be >= 0 and its bandwidth positive"
            );
            Ok((gb > 0.0).then_some(TierSpec {
                name,
                capacity_gb: gb,
                read_gb_per_s: gb_per_s,
                writes,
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
            tier(DRAM_TIER, dram_gb, self.dram_tier_gb_per_s, dram_writes)?,
            tier("ssd", ssd_gb, self.ssd_tier_gb_per_s, ssd_writes)?,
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

pub(crate) const DRAM_TIER_WRITES_CHOICES: [&str; 3] =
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
    /// Cost-weighted prefill budget (`0`: off, one budget token per prefill
    /// token): a chunk of `t` tokens after a `p`-token context spends
    /// `t * (1 + (p + t/2) / prefill_cost_context_tokens)` of its rank's
    /// budget, so ranks whose prompts sit on long contexts (DSA indexer work
    /// grows with context) take fewer tokens per step. Not vLLM.
    #[serde(default)]
    #[param(default = 0)]
    prefill_cost_context_tokens: u32,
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
            cost_context_tokens: (self.prefill_cost_context_tokens > 0)
                .then_some(self.prefill_cost_context_tokens),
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

/// Phase-switched scheduling knobs of the `speculative` selector: one prefill
/// budget shared by every attention DP partition and a bound on how long
/// prefill may starve decode. All absent keeps per-partition budgets and lets
/// prefill always win.
#[derive(Debug, Clone, Copy, Default, PartialEq, Deserialize, ParamStruct)]
pub struct PhaseSwitchSpec {
    /// `per-partition` (default): each partition spends `max_batch_tokens`.
    /// `shared`: all partitions together spend `shared_prefill_max_batch_tokens`
    /// on prefill, started prompts first in global start order, then fresh
    /// prompts merged by arrival over the partitions' queue heads.
    #[serde(default)]
    #[param(string, default = "per-partition", choices = PREFILL_BUDGET_SCOPE_CHOICES)]
    prefill_budget_scope: PrefillBudgetScopeKind,
    /// The shared prefill budget in tokens; required by and only read under
    /// `prefill_budget_scope: shared`.
    #[serde(default)]
    shared_prefill_max_batch_tokens: Option<u32>,
    /// After this many consecutive prefill iterations with live decode, the
    /// next iteration is decode-only. Absent: no bound.
    #[serde(default)]
    max_consecutive_prefill_iterations: Option<u32>,
    /// Once live decode has waited this many simulated ms through prefill
    /// iterations, the next iteration is decode-only. Absent: no bound.
    #[serde(default)]
    decode_starvation_ms: Option<f64>,
    /// Retired: a phase-switched server's KDA gather is priced by the
    /// measured `copy_engine_batch` L1 kernel (route `peer_pull`). Setting it
    /// is an error that says so.
    #[serde(default)]
    retained_copy_latency_us: Option<f64>,
    /// Retired with `retained_copy_latency_us`.
    #[serde(default)]
    retained_copy_us_per_piece: Option<f64>,
    /// Retired with `retained_copy_latency_us`.
    #[serde(default)]
    retained_copy_gb_per_s: Option<f64>,
    /// How a phase-switched server balances a finished context over its
    /// ranks for retention: `scatter-at-decode-end` (the owner scatters
    /// `(N - 1)/N` of the context when decode ends) or `keep-prefill-slices`
    /// (the other ranks keep their prompt slice from TP prefill through
    /// decode; the owner scatters only the outputs').
    #[serde(default)]
    #[param(
        string,
        default = "scatter-at-decode-end",
        choices = crate::worker::kv::RETAIN_REBALANCE_CHOICES
    )]
    retain_rebalance: crate::worker::kv::RetainRebalance,
}

/// DSA context-parallel prefill knobs of the `speculative` selector
/// (`worker::admission::dsa_placement`). `dsa_cp: off` (the default)
/// leaves every chunk on its owner and reads none of the others (so one sweep
/// can hold the off point); `dsa_cp_small_max_iterations` is read only under
/// `delay_to_cp`. Needs an
/// arch compiled with `dsa_context_parallel: true`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Deserialize, ParamStruct)]
pub struct DsaCpSpec {
    /// `off`, `cp8_even` (equal contiguous segments over the 8 attention DP
    /// ranks) or `cp8_waterfill` (segments that level the ranks' DSA work).
    #[serde(default)]
    #[param(string, default = "off", choices = DSA_CP_CHOICES)]
    dsa_cp: DsaCpKind,
    /// A chunk runs context-parallel only when its append exceeds this many
    /// tokens.
    #[serde(default)]
    dsa_cp_threshold_append: Option<u32>,
    /// `mixed` (default): decode runs beside a context-parallel chunk;
    /// `dedicated`: a step with one runs no decode.
    #[serde(default)]
    #[param(string, default = "mixed", choices = DSA_CP_DECODE_CHOICES)]
    dsa_cp_decode: crate::worker::admission::DsaCpDecode,
    /// `immediate` (default) or `delay_to_cp`: a step with no
    /// context-parallel chunk takes back its small chunks.
    #[serde(default)]
    #[param(string, default = "immediate", choices = DSA_CP_SMALL_CHOICES)]
    dsa_cp_small: crate::worker::admission::DsaCpSmall,
    /// Under `delay_to_cp`: consecutive steps a small chunk may wait.
    #[serde(default)]
    dsa_cp_small_max_iterations: Option<u32>,
    /// `per_request` (default): broadcast the prefix the ranks do not hold
    /// yet; `per_chunk`: the whole prefix every chunk.
    #[serde(default)]
    #[param(string, default = "per_request", choices = DSA_CP_BROADCAST_CHOICES)]
    dsa_cp_broadcast: crate::worker::admission::DsaCpBroadcast,
    /// Charge the other ranks' DSA copies (default `true`).
    #[serde(default)]
    dsa_cp_charge_copies: Option<bool>,
    /// Share of each rank's KV capacity only DSA copies may take (default 0):
    /// everything else is admitted below capacity minus the unused part.
    #[serde(default)]
    dsa_cp_copy_reserve: Option<f64>,
    /// Selective CP: a chunk past the threshold runs context-parallel only
    /// when its context before the chunk is at most this many times its
    /// append (a short append on a long prefix makes every segment rescan
    /// the prefix and every peer copy it). Absent: no limit.
    #[serde(default)]
    dsa_cp_max_prefix_per_append: Option<f64>,
    /// Load gate: no chunk runs context-parallel in a step where more than
    /// this many attention DP ranks have prefill chunks (CP only borrows idle
    /// ranks). Absent: no gate.
    #[serde(default)]
    dsa_cp_max_busy_ranks: Option<u16>,
    /// `dsa` (default): only a chunk's DSA attention runs on the segments'
    /// ranks; `layer`: every sublayer does (rows, KDA with a state exchange,
    /// MoE tokens), the logits row staying with the owner. `layer` needs an
    /// arch compiled with `layer_context_parallel: true`.
    #[serde(default)]
    #[param(string, default = "dsa", choices = DSA_CP_SCOPE_CHOICES)]
    dsa_cp_scope: crate::arch::DsaCpScope,
}

/// See [`DsaCpSpec::dsa_cp`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DsaCpKind {
    #[default]
    Off,
    Cp8Even,
    Cp8Waterfill,
}

const DSA_CP_CHOICES: [&str; 3] = ["off", "cp8_even", "cp8_waterfill"];
const DSA_CP_DECODE_CHOICES: [&str; 2] = ["mixed", "dedicated"];
const DSA_CP_SMALL_CHOICES: [&str; 2] = ["immediate", "delay_to_cp"];
const DSA_CP_BROADCAST_CHOICES: [&str; 2] = ["per_request", "per_chunk"];
const DSA_CP_SCOPE_CHOICES: [&str; 2] = ["dsa", "layer"];

impl DsaCpSpec {
    /// The resolved knobs, `None` when off; `owner` names the worker in errors.
    pub(crate) fn resolve(
        &self,
        owner: &str,
    ) -> Result<Option<crate::worker::admission::DsaCpConfig>> {
        use crate::worker::admission::{DsaCpConfig, DsaCpSmall, DsaCpSplit};
        let split = match self.dsa_cp {
            DsaCpKind::Off => return Ok(None),
            DsaCpKind::Cp8Even => DsaCpSplit::Even,
            DsaCpKind::Cp8Waterfill => DsaCpSplit::WaterFill,
        };
        let threshold_append = self
            .dsa_cp_threshold_append
            .with_context(|| format!("{owner}: dsa_cp needs dsa_cp_threshold_append (tokens)"))?;
        let small_max_iterations = match self.dsa_cp_small {
            DsaCpSmall::Immediate => 0,
            DsaCpSmall::DelayToCp => {
                let n = self.dsa_cp_small_max_iterations.with_context(|| {
                    format!("{owner}: dsa_cp_small: delay_to_cp needs dsa_cp_small_max_iterations")
                })?;
                ensure!(n > 0, "{owner}: dsa_cp_small_max_iterations must be > 0");
                n
            }
        };
        Ok(Some(DsaCpConfig {
            split,
            threshold_append,
            decode: self.dsa_cp_decode,
            small: self.dsa_cp_small,
            small_max_iterations,
            broadcast: self.dsa_cp_broadcast,
            charge_copies: self.dsa_cp_charge_copies.unwrap_or(true),
            copy_reserve_ppm: {
                let reserve = self.dsa_cp_copy_reserve.unwrap_or(0.0);
                ensure!(
                    (0.0..1.0).contains(&reserve),
                    "{owner}: dsa_cp_copy_reserve {reserve} must be in [0, 1)"
                );
                ensure!(
                    reserve == 0.0 || self.dsa_cp_charge_copies.unwrap_or(true),
                    "{owner}: dsa_cp_copy_reserve needs dsa_cp_charge_copies"
                );
                (reserve * 1e6).round() as u32
            },
            max_prefix_per_append_milli: match self.dsa_cp_max_prefix_per_append {
                None => None,
                Some(ratio) => {
                    ensure!(
                        ratio >= 0.0 && ratio.is_finite(),
                        "{owner}: dsa_cp_max_prefix_per_append {ratio} must be >= 0"
                    );
                    Some((ratio * 1e3).round() as u64)
                }
            },
            max_busy_ranks: self.dsa_cp_max_busy_ranks,
            scope: self.dsa_cp_scope,
        }))
    }
}

/// See [`PhaseSwitchSpec::prefill_budget_scope`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PrefillBudgetScopeKind {
    #[default]
    PerPartition,
    Shared,
}

const PREFILL_BUDGET_SCOPE_CHOICES: [&str; 2] = ["per-partition", "shared"];

/// The copy-engine constants `retained_copy_latency_us`,
/// `retained_copy_us_per_piece` and `retained_copy_gb_per_s` are retired:
/// every peer copy-engine move is priced by the measured `copy_engine_batch`
/// kernel. Setting any of them is an error naming them.
fn reject_retired_copy_keys(
    owner: &str,
    latency_us: Option<f64>,
    us_per_piece: Option<f64>,
    gb_per_s: Option<f64>,
) -> Result<()> {
    let retired: Vec<&str> = [
        ("retained_copy_latency_us", latency_us),
        ("retained_copy_us_per_piece", us_per_piece),
        ("retained_copy_gb_per_s", gb_per_s),
    ]
    .into_iter()
    .filter_map(|(name, value)| value.is_some().then_some(name))
    .collect();
    ensure!(
        retired.is_empty(),
        "{owner}: {} retired: copy-engine moves are priced by the measured \
         copy_engine_batch kernel (route peer_pull, profiled per GPU in profile.db); \
         remove the key(s)",
        retired.join(", ")
    );
    Ok(())
}

impl PhaseSwitchSpec {
    /// Errors when a retired copy-engine constant is set.
    fn reject_retired_copy_keys(&self, owner: &str) -> Result<()> {
        reject_retired_copy_keys(
            owner,
            self.retained_copy_latency_us,
            self.retained_copy_us_per_piece,
            self.retained_copy_gb_per_s,
        )
    }

    pub(crate) fn resolve(
        self,
        owner: &str,
        batch_policy: BatchPolicy,
    ) -> Result<crate::worker::admission::PhaseSwitchConfig> {
        let shared_prefill_tokens = match self.prefill_budget_scope {
            PrefillBudgetScopeKind::PerPartition => {
                ensure!(
                    self.shared_prefill_max_batch_tokens.is_none(),
                    "{owner}: shared_prefill_max_batch_tokens needs prefill_budget_scope: shared"
                );
                None
            }
            PrefillBudgetScopeKind::Shared => {
                let tokens = self.shared_prefill_max_batch_tokens.with_context(|| {
                    format!(
                        "{owner}: prefill_budget_scope: shared needs \
                         shared_prefill_max_batch_tokens"
                    )
                })?;
                ensure!(
                    tokens > 0,
                    "{owner}: shared_prefill_max_batch_tokens must be positive"
                );
                ensure!(
                    !batch_policy.mixes(),
                    "{owner}: a shared prefill budget spans prefill-only iterations; \
                     batch_policy mix gives each partition its own mixed budget"
                );
                Some(tokens)
            }
        };
        let bounded = self.max_consecutive_prefill_iterations.is_some()
            || self.decode_starvation_ms.is_some();
        ensure!(
            !bounded || !batch_policy.mixes(),
            "{owner}: max_consecutive_prefill_iterations / decode_starvation_ms bound \
             prefill-only iterations; batch_policy mix never starves decode"
        );
        ensure!(
            self.max_consecutive_prefill_iterations
                .is_none_or(|n| n > 0),
            "{owner}: max_consecutive_prefill_iterations must be positive"
        );
        ensure!(
            self.decode_starvation_ms
                .is_none_or(|ms| ms.is_finite() && ms > 0.0),
            "{owner}: decode_starvation_ms must be a positive number"
        );
        Ok(crate::worker::admission::PhaseSwitchConfig {
            shared_prefill_tokens,
            max_consecutive_prefill_iterations: self.max_consecutive_prefill_iterations,
            decode_starvation: self
                .decode_starvation_ms
                .map(|ms| crate::common::Time::from_ns((ms * 1e6).round() as u64)),
        })
    }
}

/// SGLang's prefill delayer and `prefill_max_requests`, flattened into both
/// colocated chunked selectors (`chunked_prefill`, `speculative`); see
/// `admission/prefill_delayer.rs`. Off by default.
#[derive(Debug, Clone, Copy, Default, PartialEq, Deserialize, ParamStruct)]
pub struct PrefillDelayerSpec {
    /// Negotiate fresh-prompt admission across the attention DP ranks once
    /// per pass (SGLang `enable_prefill_delayer`).
    #[serde(default)]
    #[param(default = false)]
    prefill_delayer: bool,
    /// At most this many passes per wait, minus one (SGLang default 30).
    #[serde(default)]
    prefill_delayer_max_delay_passes: Option<u32>,
    /// A prefillable rank whose KV usage is below this releases the pass.
    #[serde(default)]
    prefill_delayer_token_usage_low_watermark: Option<f64>,
    /// Opt-in queue trigger: wait until each rank's queue reaches
    /// `min(running * ratio, prefill_max_requests or max_prefill_bs)`.
    #[serde(default)]
    prefill_delayer_queue_min_ratio: Option<f64>,
    /// The queue trigger's cap on one wait, in simulated ms (SGLang reads
    /// wall time; default 5000).
    #[serde(default)]
    prefill_delayer_max_delay_ms: Option<f64>,
    /// Prefill attempts each rank's tracker keeps (SGLang default 16).
    #[serde(default)]
    prefill_delayer_bs_window: Option<u32>,
    /// Sim-only: ms between two delayed passes that ran nothing; absent or
    /// 0 is the next simulator tick.
    #[serde(default)]
    prefill_delayer_idle_pass_ms: Option<f64>,
    /// The delayer's per-rank `max_running_requests`. Absent: the speculative
    /// selector derives `max_batch_tokens / (draft_tokens + 1 + drafting
    /// slots)`; `chunked_prefill` requires it. Read only by the delayer; it
    /// does not cap admission.
    #[serde(default)]
    max_running_requests: Option<u32>,
    /// Per attention DP rank, at most this many fresh prompts admitted per
    /// iteration (SGLang `add_one_req`; started chunks do not count), and the
    /// delayer's queue-trigger cap. Absent: no cap.
    #[serde(default)]
    prefill_max_requests: Option<u32>,
}

impl PrefillDelayerSpec {
    /// The delayer (`None` when off) and `prefill_max_requests`.
    pub(crate) fn resolve(
        self,
        owner: &str,
        speculative: bool,
    ) -> Result<(
        Option<crate::worker::admission::PrefillDelayerConfig>,
        Option<u32>,
    )> {
        ensure!(
            self.prefill_max_requests.is_none_or(|cap| cap > 0),
            "{owner}: prefill_max_requests must be positive"
        );
        if !self.prefill_delayer {
            ensure!(
                self.prefill_delayer_max_delay_passes.is_none()
                    && self.prefill_delayer_token_usage_low_watermark.is_none()
                    && self.prefill_delayer_queue_min_ratio.is_none()
                    && self.prefill_delayer_max_delay_ms.is_none()
                    && self.prefill_delayer_bs_window.is_none()
                    && self.prefill_delayer_idle_pass_ms.is_none()
                    && self.max_running_requests.is_none(),
                "{owner}: prefill_delayer_* and max_running_requests need prefill_delayer: true"
            );
            return Ok((None, self.prefill_max_requests));
        }
        let max_delay_passes = self.prefill_delayer_max_delay_passes.unwrap_or(30);
        ensure!(
            max_delay_passes > 0,
            "{owner}: prefill_delayer_max_delay_passes must be positive"
        );
        if let Some(low) = self.prefill_delayer_token_usage_low_watermark {
            ensure!(
                low.is_finite() && low > 0.0 && low <= 1.0,
                "{owner}: prefill_delayer_token_usage_low_watermark must be in (0, 1]"
            );
        }
        if let Some(ratio) = self.prefill_delayer_queue_min_ratio {
            ensure!(
                ratio.is_finite() && ratio > 0.0,
                "{owner}: prefill_delayer_queue_min_ratio must be > 0"
            );
        }
        let max_delay_ms = self.prefill_delayer_max_delay_ms.unwrap_or(5000.0);
        ensure!(
            max_delay_ms.is_finite() && max_delay_ms > 0.0,
            "{owner}: prefill_delayer_max_delay_ms must be > 0"
        );
        let bs_window = self.prefill_delayer_bs_window.unwrap_or(16);
        ensure!(
            bs_window > 0,
            "{owner}: prefill_delayer_bs_window must be positive"
        );
        let idle_pass_ms = self.prefill_delayer_idle_pass_ms.unwrap_or(0.0);
        ensure!(
            idle_pass_ms.is_finite() && idle_pass_ms >= 0.0,
            "{owner}: prefill_delayer_idle_pass_ms must be >= 0"
        );
        ensure!(
            self.max_running_requests.is_none_or(|max| max > 0),
            "{owner}: max_running_requests must be positive"
        );
        ensure!(
            speculative || self.max_running_requests.is_some(),
            "{owner}: prefill_delayer on chunked_prefill needs max_running_requests"
        );
        Ok((
            Some(crate::worker::admission::PrefillDelayerConfig {
                max_delay_passes,
                token_usage_low_watermark: self.prefill_delayer_token_usage_low_watermark,
                queue_min_ratio: self.prefill_delayer_queue_min_ratio,
                max_delay: Time::from_ms(max_delay_ms),
                bs_window,
                idle_pass: Time::from_ms(idle_pass_ms),
                max_running_requests: self.max_running_requests,
            }),
            self.prefill_max_requests,
        ))
    }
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

/// serde fallback for the speculative selector's `batch_policy`.
const fn default_batch_policy() -> BatchPolicy {
    BatchPolicy::Mix
}

/// Iteration-wise worker provider.
#[derive(Debug, Clone, Deserialize, ProviderSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum IterWorkerSel {
    Barebone {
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
        /// Optional per-iteration token budget. When set, admission reserves the
        /// budget for the live decodes (1 tok/req) first, then admits whole
        /// prefills (in `pending_order`) until the
        /// remaining budget is exhausted; a single over-long prefill is still
        /// force-admitted when the group holds budget but nothing yet. None =
        /// unbounded (`u32::MAX` internally). (Distinct from
        /// `ChunkedPrefill::max_batch_tokens`, which is a hard cap that chunks
        /// prefills to fit; this budget is soft — one whole prefill may exceed it.)
        #[serde(default)]
        max_batch_tokens: Option<u32>,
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
    /// Multi-group HP/DP worker: maintains one KV partition state per attention
    /// DP shard (count comes from the arch's `num_attn_dp_groups`). Pairs with a
    /// DP-attention arch such as `llama3_dp_attn_tp_ffn`.
    HpUnified {
        /// GPU memory for the worker (GB; primarily KV cache budget). Sizes each
        /// DP shard's KV pool.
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
        /// Optional per-iteration token budget, applied PER DP group (each shard
        /// reserves its own live decodes then fills its own remainder). See
        /// `Barebone::max_batch_tokens`. None = unbounded (`u32::MAX`
        /// internally).
        #[serde(default)]
        max_batch_tokens: Option<u32>,
        /// Order in which queued requests are offered to the admission gates.
        /// `session-start` favours long-lived conversations (and so the largest
        /// retained prefixes); `fifo` is plain request arrival order.
        #[serde(default)]
        #[param(string, default = "session-start", choices = PENDING_ORDER_CHOICES)]
        pending_order: PendingOrderKind,
        /// Whether completed-session KV may reuse each partition's idle KV.
        #[serde(default)]
        #[param(string, default = "opportunistic", choices = PREFIX_CACHE_MODE_CHOICES)]
        prefix_cache_mode: PrefixCacheMode,
        /// Victim policy used only when retained session KV is enabled.
        #[serde(default)]
        #[param(string, default = "lru", choices = PREFIX_CACHE_POLICY_CHOICES)]
        prefix_cache_policy: PrefixCachePolicy,
        /// Optional per-partition retained-prefix ceiling (GB). None uses all
        /// dynamically available attention KV slack.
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
        max_batch_tokens: u32,
        /// How resident decode shares an iteration with chunked prefill.
        /// `mix` charges both to the same token budget. Under
        /// `separate-prefill-priority`, any runnable prefill makes that
        /// partition's iteration prefill-only; resident decode resumes when no
        /// prefill batch can run.
        #[param(string, default = "mix", choices = BATCH_POLICY_CHOICES)]
        batch_policy: BatchPolicy,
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
        /// SGLang's prefill delayer and `prefill_max_requests`; see
        /// [`PrefillDelayerSpec`].
        #[serde(flatten)]
        prefill_delayer: PrefillDelayerSpec,
        /// DSA context-parallel prefill; see [`DsaCpSpec`]. Needs an arch
        /// whose ordinary (iter-wise) face compiled `dsa_context_parallel`.
        #[serde(flatten)]
        dsa_cp: DsaCpSpec,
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
        max_batch_tokens: u32,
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
        /// SGLang's prefill delayer and `prefill_max_requests`; see
        /// [`PrefillDelayerSpec`].
        #[serde(flatten)]
        prefill_delayer: PrefillDelayerSpec,
        /// Shared prefill budget and decode-starvation bound; see
        /// [`PhaseSwitchSpec`].
        #[serde(flatten)]
        phase_switch: PhaseSwitchSpec,
        /// DSA context-parallel prefill; see [`DsaCpSpec`].
        #[serde(flatten)]
        dsa_cp: DsaCpSpec,
        /// As the prefill pool of a `pd` deployment (an attention-DP prefill
        /// instance), what the worker does with a request's context once the
        /// decode side's pull lands: `retain` (default) keeps it as the
        /// session's retained prefix on its rank, `drop` frees it. Only a
        /// `pd` deployment's prefill pool reads it.
        #[serde(default)]
        #[param(string, choices = PD_RELEASE_CHOICES)]
        pd_release: Option<PdRelease>,
        /// As the prefill pool of a `pd` deployment, where the decode sends
        /// each finished session round's whole context: `none` (default)
        /// nowhere, `sticky-prefill` back to the rank that prefilled it (see
        /// [`WritebackTarget`]; `shared-pool` is not wired here). Only a `pd`
        /// deployment's prefill pool reads it.
        #[serde(default)]
        #[param(string, choices = WRITEBACK_TARGET_CHOICES)]
        writeback_target: Option<WritebackTarget>,
        /// With `writeback_target: sticky-prefill`, where the write-back lands
        /// on the rank: only `dram` (its DRAM tier, at once) is wired for an
        /// attention-DP prefill (see [`WritebackLanding`]). Only a `pd`
        /// deployment's prefill pool reads it.
        #[serde(default)]
        #[param(string, choices = WRITEBACK_LANDING_CHOICES)]
        writeback_landing: Option<WritebackLanding>,
        /// As the decode pool of a `pd` deployment: the most requests a rank
        /// decodes or pulls at once; a hand-off placed on a rank at the cap
        /// waits in its queue (its pull does not start) until a request
        /// leaves. Unset: only KV capacity bounds it. Not vLLM (a
        /// `max_num_seqs`-like admission smoother). Only a `pd` deployment's
        /// decode pool reads it.
        #[serde(default)]
        pd_decode_rank_cap: Option<u32>,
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
        max_batch_tokens: u32,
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
        /// nowhere, `sticky-prefill` back to this pipeline, `shared-pool`
        /// into the deployment's `shared_pool` (see [`WritebackTarget`]).
        /// Only a `pd` deployment reads it.
        #[serde(default)]
        #[param(string, choices = WRITEBACK_TARGET_CHOICES)]
        writeback_target: Option<WritebackTarget>,
        /// With `writeback_target: sticky-prefill`, where the write-back
        /// lands on this pipeline: `hbm` (default) as the retained prefix,
        /// waiting for HBM's loading area; `dram` in the DRAM tier at once,
        /// evicting down the tier chain (see [`WritebackLanding`]). Only a
        /// `pd` deployment reads it.
        #[serde(default)]
        #[param(string, choices = WRITEBACK_LANDING_CHOICES)]
        writeback_landing: Option<WritebackLanding>,
        /// With `writeback_target: sticky-prefill`, what the write-back
        /// sends: `full` (default) the whole context, `delta` only the
        /// tokens this pipeline does not still hold (see
        /// [`WritebackPayload`]). Only a `pd` deployment reads it.
        #[serde(default)]
        #[param(string, choices = WRITEBACK_PAYLOAD_CHOICES)]
        writeback_payload: Option<WritebackPayload>,
        /// As the prefill pool of a `pd` deployment, the bound on the KV the
        /// pipeline commits to requests it has not yet released to the
        /// decode (running prefills, held hand-offs, started tier reads at
        /// their whole footprint), as a fraction of its HBM KV capacity in
        /// (0, 1]: a fresh request is admitted, or its tier read started,
        /// only within it, or when nothing is pending. Unset: with
        /// `writeback_target: sticky-prefill` landing in HBM, the capacity less
        /// `prefix_tier_loading_area`, which keeps the loading area free for
        /// write-backs so the prefill and decode cannot wait on each other
        /// (`admission/pd_handoff.rs`); otherwise unbounded. Not vLLM. Only
        /// a `pd` deployment reads it.
        #[serde(default)]
        pd_max_pending_kv_fraction: Option<f64>,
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
    /// PD prefill half: prefills then hands off to a decode pool (no local decode).
    PdPrefill {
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
        /// Whether completed-session KV may reuse idle prefill-worker KV.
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
    /// PD decode half: admits already-prefilled requests straight into decode.
    PdDecode {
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
    },
}

impl IterWorkerSel {
    /// The selector's KV accounting knobs; every iteration-wise worker owns KV.
    pub(crate) fn kv_accounting(&self) -> KvAccountingSpec {
        match self {
            Self::Barebone { kv_accounting, .. }
            | Self::HpUnified { kv_accounting, .. }
            | Self::ChunkedPrefill { kv_accounting, .. }
            | Self::Speculative { kv_accounting, .. }
            | Self::PipelineChunkedPrefill { kv_accounting, .. }
            | Self::PdPrefill { kv_accounting, .. }
            | Self::PdDecode { kv_accounting, .. } => kv_accounting.clone(),
        }
    }

    /// A pipeline selector's balanced retention, its pull priced by the
    /// measured copy engine on `gpu_name`; `None` when off or for any other
    /// selector.
    pub(crate) fn balanced_retention(
        &self,
        owner: &str,
        gpu_name: &str,
        bridge: &crate::timing::PerfApiBridge,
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
        reject_retired_copy_keys(
            owner,
            *retained_copy_latency_us,
            *retained_copy_us_per_piece,
            *retained_copy_gb_per_s,
        )?;
        if !*balanced_retained_kv {
            return Ok(None);
        }
        ensure!(
            *retained_copy_pieces_per_block > 0,
            "{owner}: retained_copy_pieces_per_block must be > 0"
        );
        Ok(Some(crate::worker::kv::BalancedRetentionSpec {
            copy: crate::worker::shared::copy_engine::CopyEngine::profiled(
                crate::timing::kernels::CopyRoute::PeerPull,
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
        match self {
            Self::ChunkedPrefill {
                prefill_delayer,
                dsa_cp,
                ..
            } => {
                (config.prefill_delayer, config.prefill_max_requests) =
                    prefill_delayer.resolve(owner, false)?;
                config.dsa_cp = dsa_cp.resolve(owner)?;
            }
            Self::Speculative {
                prefill_delayer,
                phase_switch,
                batch_policy,
                dsa_cp,
                ..
            } => {
                (config.prefill_delayer, config.prefill_max_requests) =
                    prefill_delayer.resolve(owner, true)?;
                config.phase_switch = phase_switch.resolve(owner, *batch_policy)?;
                phase_switch.reject_retired_copy_keys(owner)?;
                config.retain_rebalance = phase_switch.retain_rebalance;
                config.dsa_cp = dsa_cp.resolve(owner)?;
            }
            _ => {}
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
                config.force_schedule.is_none(),
                "{owner}: square_lambda_per_s replaces force_schedule_after_ms; set one"
            );
            config.started_order = StartedOrder::Ranked;
        }
        ensure!(
            config.phase_switch.shared_prefill_tokens.is_none()
                || (config.started_order == StartedOrder::StartOrder
                    && !config.microbatch_budget.varies()),
            "{owner}: prefill_budget_scope: shared fills started prompts in global start \
             order with a fixed budget; it does not combine with srpt, square_lambda_per_s \
             or a varying microbatch budget"
        );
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
    fn the_prefill_delayer_resolves_sglang_defaults_and_rejects_orphan_knobs() {
        let config =
            chunked_scheduling("speculative", "draft_tokens: 5\nprefill_delayer: true\n").unwrap();
        let delayer = config.prefill_delayer.expect("delayer on");
        assert_eq!(delayer.max_delay_passes, 30);
        assert_eq!(delayer.bs_window, 16);
        assert_eq!(delayer.max_delay, Time::from_ms(5000.0));
        assert_eq!(delayer.max_running_requests, None);
        assert!(chunked_scheduling("chunked_prefill", "prefill_delayer: true\n").is_err());
        assert!(chunked_scheduling(
            "chunked_prefill",
            "prefill_delayer: true\nmax_running_requests: 64\n"
        )
        .is_ok());
        assert!(chunked_scheduling(
            "speculative",
            "draft_tokens: 5\nprefill_delayer_max_delay_passes: 5\n"
        )
        .is_err());
        assert!(chunked_scheduling(
            "speculative",
            "draft_tokens: 5\nprefill_delayer: true\nprefill_delayer_token_usage_low_watermark: 1.5\n"
        )
        .is_err());
        let capped = chunked_scheduling("chunked_prefill", "prefill_max_requests: 4\n").unwrap();
        assert_eq!(
            (capped.prefill_delayer, capped.prefill_max_requests),
            (None, Some(4))
        );
        assert!(chunked_scheduling("chunked_prefill", "prefill_max_requests: 0\n").is_err());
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
            "type: barebone\nattn_gpu_memory_gb: 80.0\ngpu_time_multiplier: 1.0\n",
        )
        .expect("parse barebone worker");

        assert!(matches!(
            worker,
            IterWorkerSel::Barebone {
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
        let bridge = crate::timing::PerfApiBridge::new_uninit_for_test();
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

    #[test]
    fn dsa_cp_resolves_only_when_on_and_needs_its_threshold() {
        use crate::worker::admission::{DsaCpBroadcast, DsaCpDecode, DsaCpSmall, DsaCpSplit};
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
        assert!(spec("dsa_cp: cp8_even").is_err());
        let config = spec(
            "dsa_cp: cp8_waterfill\ndsa_cp_threshold_append: 1024\ndsa_cp_decode: dedicated\n\
             dsa_cp_small: delay_to_cp\ndsa_cp_small_max_iterations: 4\n\
             dsa_cp_broadcast: per_chunk\ndsa_cp_charge_copies: false",
        )
        .unwrap()
        .unwrap();
        assert_eq!(config.split, DsaCpSplit::WaterFill);
        assert_eq!(config.threshold_append, 1024);
        assert_eq!(config.decode, DsaCpDecode::Dedicated);
        assert_eq!(config.small, DsaCpSmall::DelayToCp);
        assert_eq!(config.small_max_iterations, 4);
        assert_eq!(config.broadcast, DsaCpBroadcast::PerChunk);
        assert!(!config.charge_copies);
        // The scope defaults to DSA only (existing presets keep their shape).
        assert_eq!(config.scope, crate::arch::DsaCpScope::Dsa);
        let layer = spec("dsa_cp: cp8_even\ndsa_cp_threshold_append: 1\ndsa_cp_scope: layer")
            .unwrap()
            .unwrap();
        assert_eq!(layer.scope, crate::arch::DsaCpScope::Layer);
        assert!(serde_yaml::from_str::<DsaCpSpec>("dsa_cp_scope: ffn").is_err());
        assert!(
            spec("dsa_cp: cp8_even\ndsa_cp_threshold_append: 1\ndsa_cp_small: delay_to_cp")
                .is_err()
        );
    }

    /// A phase-switched server's copy constants are retired the same way.
    #[test]
    fn retired_phase_switch_copy_constants_are_rejected() {
        let err = chunked_scheduling(
            "speculative",
            "draft_tokens: 7\nretained_copy_latency_us: 29.0\n",
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("retained_copy_latency_us retired"), "{err}");
        assert!(chunked_scheduling("speculative", "draft_tokens: 7\n").is_ok());
    }
}
