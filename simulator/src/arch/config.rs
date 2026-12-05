//! Arch (L4) config surface — the model-arch *selectors*, co-located with the L4
//! implementations they pick (L4 design).
//!
//! Each selector is a serde tagged enum (`#[serde(tag = "type")]`): choosing the
//! tag is the only way that variant's params appear — no global union,
//! provider-first. `model_config` + dims belong to the arch (the layer that
//! consumes them), so every arch variant flattens [`ModelSpec`]. arch and worker
//! are symmetric sibling providers (not nested).
//!
//! Iter-wise Llama selectors, three Qwen3-MoE execution graphs (native BF16,
//! native FP8, vLLM-aligned FP8), and two GLM-5.2 DSA/MoE graphs (native and
//! vLLM-aligned) build today. Each has a distinct selector and L4
//! implementation; precision/backend selection is therefore not hidden behind an
//! in-arch recipe branch, and a `_vllm_` variant differs from its sibling only in
//! how finely it cuts the same work into leaves, so a measured nsys timeline can
//! be reconciled leaf by leaf. They pair with the same `hp_unified` worker as the
//! DP-attn dense variant (one KV partition state per attn-DP shard).
//!
//! NOTE (serde): `#[serde(deny_unknown_fields)]` is silently ignored on
//! internally-tagged enum variants, so a typo inside an arch payload is NOT
//! caught here — the launcher's schema walk is the authoritative typo guard.
//!
//! Launcher schema is *derived*: `#[derive(ParamStruct)]` on [`ModelSpec`] emits
//! its `PARAMS` (the model fields every arch tag carries), and
//! `#[derive(ProviderSchema)]` on each selector emits a `SCHEMA` of
//! `(tag, params)` rows; `schema::dump::list_params` aggregates them. Defaults /
//! cache-key flags / descriptions live once, on the fields themselves.

use serde::Deserialize;

use schema_derive::{ParamStruct, ProviderSchema};

use super::glm52_model_cfg::Glm52MtpMode;
use super::ergo_neuron_fp8::MoeDispatch as ErgoMoeDispatch;
use super::glm53_flash_neuron_fp8::RegionGranularity as Glm53NeuronRegionGranularity;
use super::qwen4_exp_model_cfg::{PleTableResidency, Qwen4ExpCacheDtype};

/// Model identity + layer controls. Flattened into every arch tag (§4), so it
/// carries no `deny_unknown_fields` (the flattened struct must let the arch's
/// own sharding fields through). `model_config` / `fp8` are cache-key (model
/// identity / dtype change which kernels are needed); `num_layers` /
/// `sim_num_layers` change layer COUNT, not per-layer shape, so they are not.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct ModelSpec {
    /// Path to the model config JSON (or a known model name).
    #[param(cache_key)]
    pub model_config: String,
    /// Number of transformer layers (omit to use the model config's value).
    #[serde(default)]
    pub num_layers: Option<u32>,
    /// Simulate only this many layers with scaled timing (omit = all layers).
    #[serde(default)]
    pub sim_num_layers: Option<u32>,
    /// Use FP8 precision (DeepGEMM / fp8 prefill, halved transfers).
    #[param(cache_key)]
    pub fp8: bool,
}

impl ModelSpec {
    /// The checkpoint's `max_position_embeddings`, the longest request an arch
    /// without its own `max_model_len` serves (see
    /// [`model_cfg::max_position_embeddings`](super::model_cfg::max_position_embeddings)).
    pub fn max_position_embeddings(&self) -> anyhow::Result<u32> {
        super::model_cfg::max_position_embeddings(std::path::Path::new(&self.model_config))
    }
}

// ── iter-wise contract (unified, pd) ────────────────────────────────────────

/// Where a MoE arch's expert demand comes from: synthetic uniform/random
/// demand, or a measured distribution loaded from `expert_popularity_file`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoutingKind {
    /// Even load across all experts (the v1 default).
    #[default]
    Uniform,
    /// Deterministic pseudo-random skew seeded by `routing_seed`.
    Random,
    /// Measured per-expert marginal; requires `expert_popularity_file`.
    Popularity,
    /// Recorded per-token expert routes; requires `token_corpus_file`. Unlike a
    /// marginal it keeps whole tokens, so a batch's verify blocks can be
    /// sampled as the contiguous runs they are.
    Corpus,
}

/// The `routing` choices the launcher schema advertises (mirror of [`RoutingKind`]).
const ROUTING_KINDS: [&str; 4] = ["uniform", "random", "popularity", "corpus"];

// Only the GLM-5.2 NVFP4 and DeepSeek-V4.1 archs read a token corpus so far;
// the rest advertise the marginal-backed kinds.
const MARGINAL_ROUTING_KINDS: [&str; 3] = ["uniform", "random", "popularity"];

// AFD FFN selectors do not yet accept popularity files.
const SYNTHETIC_ROUTING_KINDS: [&str; 2] = ["uniform", "random"];

/// GLM-5.2 proposer modes exposed by the iter selector. This mirrors
/// [`Glm52MtpMode`]'s serde representation.
const GLM52_MTP_MODES: [&str; 3] = ["off", "full_index", "index_share"];

const fn default_decoder_swa_bounded_replay() -> bool {
    true
}

const fn default_deepseek_v41_max_num_batched_tokens() -> u32 {
    crate::arch::deepseek_v41_vllm::MAX_BATCHED_TOKENS
}

fn default_deepseek_v41_cudagraph_capture_sizes() -> Vec<u32> {
    crate::arch::deepseek_v41_vllm::vllm_default_cudagraph_capture_sizes(
        crate::arch::deepseek_v41_vllm::MAX_BATCHED_TOKENS,
    )
}

const fn default_glm52_parallel_size() -> u16 {
    8
}

const fn default_glm52_nvfp4_parallel_size() -> u16 {
    4
}

const fn default_glm52_nvfp4_max_model_len() -> u32 {
    1_048_576
}

/// The captured GLM-5.3-Flash deployment's `--max-model-len`.
const fn default_glm53_flash_max_model_len() -> u32 {
    8192
}

/// The MiMo-V2.6-Flash capture's `--max-model-len` (its attention rows'
/// FA4 split count).
const fn default_mimo_v2_max_model_len() -> u32 {
    131_072
}

/// The Qwen3.8-27B capture's `--max-model-len`.
const fn default_qwen35_max_model_len() -> u32 {
    131_072
}

/// The Qwen3.8-Flash-Next capture's `--max-model-len`.
const fn default_qwen4_exp_max_model_len() -> u32 {
    131_072
}

/// The Qwen3.8-Flash-Next capture's MTP `num_speculative_tokens`.
const fn default_qwen4_exp_draft_tokens() -> u32 {
    3
}

/// [`Qwen4ExpCacheDtype`]'s serde representation.
const QWEN4_EXP_CACHE_DTYPES: [&str; 2] = Qwen4ExpCacheDtype::CHOICES;
/// [`PleTableResidency`]'s serde representation.
const PLE_TABLE_RESIDENCIES: [&str; 2] = PleTableResidency::CHOICES;

// ── GLM-5.3-Flash FP8 on Trainium2 (glm5-trn2 seed engine) ───────────────────

const GLM53_NEURON_REGION_GRANULARITIES: [&str; 2] = Glm53NeuronRegionGranularity::CHOICES;

const fn default_glm53_neuron_draft_tokens() -> u32 {
    3
}
const fn default_glm53_neuron_world() -> u32 {
    32
}
const fn default_glm53_neuron_attn_tp() -> u32 {
    8
}
const fn default_glm53_neuron_max_model_len() -> u32 {
    9216
}
const fn default_glm53_neuron_block_layers() -> u32 {
    4
}
const fn default_glm53_neuron_true() -> bool {
    true
}
/// Fitted on the glm5-trn2 seed engine (doc/pr/trn2-glm53-flash/ALIGNMENT.md).
/// `forward_overhead_ms` with the layer `region_host_ms` (0.9) is the measured
/// host dispatch of a whole decode forward on the slowest rank (42-46 ms for 48
/// regions, engine throttle lifted; glm5-trn2 round-2 Tick host probe): the
/// device-bound serving timelines cannot identify it. `mtp_forward_overhead_ms`
/// keeps the trn2-flashnext fit.
const fn default_glm53_neuron_region_gap_ms() -> f64 {
    0.1
}
const fn default_glm53_neuron_forward_overhead_ms() -> f64 {
    2.0
}
const fn default_glm53_neuron_mtp_forward_overhead_ms() -> f64 {
    2.0
}
const fn default_glm53_neuron_step_overhead_ms() -> f64 {
    0.12
}
const fn default_glm53_neuron_host_time_scale() -> f64 {
    1.0
}
/// One Trainium2 LNC2 core's HBM bank: 96 GiB per chip / 4 = 24 GiB.
const fn default_glm53_neuron_hbm_per_core_gb() -> f64 {
    25.769_803_776
}
const fn default_glm53_neuron_hbm_reserve_gb() -> f64 {
    2.0
}
const fn default_glm53_neuron_slots() -> u32 {
    17
}
const fn default_glm53_neuron_cmax() -> u32 {
    9216
}
fn default_glm53_neuron_prefill_buckets() -> Vec<u32> {
    vec![2048]
}
fn default_glm53_neuron_decode_buckets() -> Vec<u32> {
    vec![8, 16]
}
fn default_glm53_neuron_context_buckets() -> Vec<u32> {
    vec![2048, 4096, 8192, 9216]
}
fn glm53_neuron_impl(x: &str) -> Vec<String> {
    vec![x.to_string()]
}
fn default_glm53_neuron_torch() -> Vec<String> {
    glm53_neuron_impl("torch")
}
fn default_glm53_neuron_dsa() -> Vec<String> {
    glm53_neuron_impl("radix")
}
/// The engine's `ffn_auto`: the measured best of the two exact impls per shape.
fn default_glm53_neuron_moe() -> Vec<String> {
    vec!["dense_local".to_string(), "cte_hybrid".to_string()]
}
fn default_glm53_neuron_dense() -> Vec<String> {
    glm53_neuron_impl("dense")
}
fn default_glm53_neuron_mhc_pre() -> Vec<String> {
    glm53_neuron_impl("torch_bf16")
}

/// The serving knobs of the glm5-trn2 seed engine for GLM-5.3-Flash FP8 on
/// Trainium2, flattened into both `glm53_flash_neuron_fp8` tags. Ranks are LNC2
/// logical cores (4 per chip). See `arch/glm53_flash_neuron_fp8.rs`.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct Glm53NeuronSpec {
    /// Context cap (prompt + completion).
    #[serde(default = "default_glm53_neuron_max_model_len")]
    #[param(default = 9216, cache_key)]
    pub max_model_len: u32,
    /// Ranks (LNC2 logical cores) of one replica; the FFN spans all of them.
    #[serde(default = "default_glm53_neuron_world")]
    #[param(default = 32, cache_key)]
    pub world: u32,
    /// Attention TP group size (1, 2, 4, 8, 16); world / attn_tp DP groups.
    #[serde(default = "default_glm53_neuron_attn_tp")]
    #[param(default = 8, cache_key)]
    pub attn_tp: u32,
    /// FFN expert parallelism; omitted = world (the engine's only layout).
    #[serde(default)]
    #[param(cache_key)]
    pub moe_ep: Option<u32>,
    /// `layer` (one region per layer, the engine) or `block` (what-if).
    #[serde(default)]
    #[param(string, default = "layer", choices = GLM53_NEURON_REGION_GRANULARITIES, cache_key)]
    pub region_granularity: Glm53NeuronRegionGranularity,
    /// Layers per region under `block`.
    #[serde(default = "default_glm53_neuron_block_layers")]
    #[param(default = 4, cache_key)]
    pub block_layers: u32,
    /// Every DP group runs the forward's padded shape (SPMD).
    #[serde(default = "default_glm53_neuron_true")]
    #[param(default = true, cache_key)]
    pub spmd_padding: bool,
    /// f_g on the decode-side compute leaves.
    #[serde(default)]
    pub region_device_factor: Option<f64>,
    /// f_g on the prefill forwards' compute leaves; omitted = the seed-engine
    /// fit (1.78).
    #[serde(default)]
    pub prefill_device_factor: Option<f64>,
    /// Host dispatch per region (ms); omitted = the granularity's fit.
    #[serde(default)]
    pub region_host_ms: Option<f64>,
    /// Device per region launch outside the regions (ms).
    #[serde(default = "default_glm53_neuron_region_gap_ms")]
    #[param(default = 0.1)]
    pub region_gap_ms: f64,
    /// Host work per target forward (ms), overlapping the device.
    #[serde(default = "default_glm53_neuron_forward_overhead_ms")]
    #[param(default = 2.0)]
    pub forward_overhead_ms: f64,
    /// Host work per MTP forward (ms).
    #[serde(default = "default_glm53_neuron_mtp_forward_overhead_ms")]
    #[param(default = 2.0)]
    pub mtp_forward_overhead_ms: f64,
    /// Host per step outside the forwards (ms).
    #[serde(default = "default_glm53_neuron_step_overhead_ms")]
    #[param(default = 0.12)]
    pub step_overhead_ms: f64,
    /// What-if: scales every host constant.
    #[serde(default = "default_glm53_neuron_host_time_scale")]
    #[param(default = 1.0)]
    pub host_time_scale: f64,
    /// Compiled prefill chunk sizes (multiples of attn_tp).
    #[serde(default = "default_glm53_neuron_prefill_buckets")]
    pub prefill_buckets: Vec<u32>,
    /// Compiled decode batch sizes per DP group (multiples of attn_tp).
    #[serde(default = "default_glm53_neuron_decode_buckets")]
    pub decode_buckets: Vec<u32>,
    /// Compiled DSA context buckets.
    #[serde(default = "default_glm53_neuron_context_buckets")]
    pub context_buckets: Vec<u32>,
    /// HBM of one LNC2 core (GB).
    #[serde(default = "default_glm53_neuron_hbm_per_core_gb")]
    #[param(default = 25.769803776)]
    pub hbm_per_core_gb: f64,
    /// Runtime and activation reserve per core (GB).
    #[serde(default = "default_glm53_neuron_hbm_reserve_gb")]
    #[param(default = 2.0)]
    pub hbm_reserve_gb: f64,
    /// Engine request slots per DP group (slot 0 is scratch).
    #[serde(default = "default_glm53_neuron_slots")]
    #[param(default = 17, cache_key)]
    pub slots: u32,
    /// Per-slot DSA cache length the engine preallocates.
    #[serde(default = "default_glm53_neuron_cmax")]
    #[param(default = 9216, cache_key)]
    pub cmax: u32,
    #[serde(default = "default_glm53_neuron_torch")]
    pub kda_prefill_impls: Vec<String>,
    #[serde(default = "default_glm53_neuron_torch")]
    pub kda_decode_impls: Vec<String>,
    #[serde(default = "default_glm53_neuron_dsa")]
    pub dsa_impls: Vec<String>,
    #[serde(default = "default_glm53_neuron_moe")]
    pub moe_impls: Vec<String>,
    #[serde(default = "default_glm53_neuron_dense")]
    pub dense_ffn_impls: Vec<String>,
    #[serde(default = "default_glm53_neuron_mhc_pre")]
    pub mhc_pre_impls: Vec<String>,
    #[serde(default = "default_glm53_neuron_torch")]
    pub mhc_post_impls: Vec<String>,
    #[serde(default = "default_glm53_neuron_torch")]
    pub lm_head_impls: Vec<String>,
    #[serde(default = "default_glm53_neuron_torch")]
    pub embed_impls: Vec<String>,
    /// What-if device scales, `kind=factor` or `kind@min_rows=factor`.
    #[serde(default)]
    pub kind_time_scale: Vec<String>,
}

// ── Ergo FP8 on Trainium2 (ergo-trn2 engine, planned) ─────────────────────────

const ERGO_NEURON_MOE_DISPATCH: [&str; 2] = ErgoMoeDispatch::CHOICES;

const fn default_ergo_world() -> u32 {
    64
}
const fn default_ergo_max_model_len() -> u32 {
    1_048_576
}
const fn default_ergo_cp_prefill_overhead() -> f64 {
    1.45
}
const fn default_ergo_one() -> f64 {
    1.0
}
const fn default_ergo_kv_bytes() -> u64 {
    2
}
const fn default_ergo_moe_tp() -> u32 {
    1
}
const fn default_ergo_global_cp() -> u32 {
    8
}
/// The world all-to-all is measured (j85); 1.0 = the measured table.
const fn default_ergo_a2a_factor() -> f64 {
    1.0
}
const fn default_ergo_region_gap_ms() -> f64 {
    0.05
}
const fn default_ergo_host_time_scale() -> f64 {
    0.28
}
const fn default_ergo_hbm_reserve_gb() -> f64 {
    2.5
}
/// Per-output-channel fp32 scales (docs/INTERFACES.md "Expert weight format"):
/// 48 KiB per 64 MiB expert.
const fn default_ergo_expert_scale_overhead() -> f64 {
    48.0 / 65536.0
}
fn default_ergo_decode_buckets() -> Vec<u32> {
    vec![8]
}
fn default_ergo_est() -> Vec<String> {
    vec!["est".to_string()]
}

/// The serving knobs of the (planned) ergo-trn2 engine for Amazon Ergo with FP8
/// experts on Trainium2 LNC2 cores. See `arch/ergo_neuron_fp8.rs`; host
/// constants default to the glm5-trn2 R18 fit.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct ErgoNeuronSpec {
    #[serde(default = "default_ergo_max_model_len")]
    #[param(default = 1048576, cache_key)]
    pub max_model_len: u32,
    #[serde(default = "default_ergo_world")]
    #[param(default = 64, cache_key)]
    pub world: u32,
    #[serde(default = "default_glm53_neuron_attn_tp")]
    #[param(default = 8, cache_key)]
    pub attn_tp: u32,
    /// DP groups a global layer's KV is striped over (context parallel).
    #[serde(default = "default_ergo_global_cp")]
    #[param(default = 8, cache_key)]
    pub global_cp: u32,
    #[serde(default)]
    #[param(string, default = "all_gather", choices = ERGO_NEURON_MOE_DISPATCH, cache_key)]
    pub moe_dispatch: ErgoMoeDispatch,
    /// Expert TP (EP = world / moe_tp).
    #[serde(default = "default_ergo_moe_tp")]
    #[param(default = 1, cache_key)]
    pub moe_tp: u32,
    /// All-gather dispatch: routed outputs combined by an all-to-all of per-route
    /// bf16 rows (shared-expert partial still reduce-scatters).
    #[serde(default = "default_glm53_neuron_true")]
    #[param(default = true, cache_key)]
    pub moe_combine_a2a: bool,
    /// What-if: 1 = FP8 global-layer KV (not approved), 2 = BF16.
    #[serde(default = "default_ergo_kv_bytes")]
    #[param(default = 2, cache_key)]
    pub global_kv_bytes: u64,
    /// TP group one core per chip, CP on chip pairs (TP8 x CP8 map, j85).
    #[serde(default)]
    #[param(default = false, cache_key)]
    pub tp_strided: bool,
    /// Decode collectives by the fused-in-region model (j111/j129/j133).
    #[serde(default = "default_glm53_neuron_true")]
    #[param(default = true, cache_key)]
    pub fused_coll: bool,
    /// Prefill layers per region (0 = region_granularity) and per-region cost (ms).
    #[serde(default)]
    #[param(default = 0, cache_key)]
    pub prefill_block_layers: u32,
    /// j178 fold model for global decode attention; skip padded rows; per-row folds.
    #[serde(default = "default_glm53_neuron_true")]
    #[param(default = true, cache_key)]
    pub decode_fold_model: bool,
    #[serde(default)]
    #[param(default = false, cache_key)]
    pub skip_padded_rows: bool,
    #[serde(default)]
    #[param(default = false, cache_key)]
    pub per_row_folds: bool,
    #[serde(default)]
    #[param(default = 0.0)]
    pub prefill_region_ms: f64,
    #[serde(default = "default_ergo_one")]
    #[param(default = 1.0)]
    pub prefill_regions_per_layer: f64,
    #[serde(default)]
    #[param(default = 0.0)]
    pub prefill_moe_ms_per_k: f64,
    #[serde(default)]
    #[param(default = 0.0)]
    pub decode_moe_ms: f64,
    #[serde(default)]
    #[param(default = 0.0)]
    pub decode_embed_ms: f64,
    #[serde(default)]
    #[param(default = 0.0)]
    pub decode_step_extra_ms: f64,
    #[serde(default)]
    #[param(default = 0.0)]
    pub host_step_ms: f64,
    #[serde(default = "default_ergo_one")]
    #[param(default = 1.0)]
    pub coll_b_scale: f64,
    #[serde(default = "default_ergo_one")]
    #[param(default = 1.0)]
    pub coll_a_scale: f64,
    #[serde(default = "default_ergo_one")]
    #[param(default = 1.0)]
    pub coll_moe_a_scale: f64,
    #[serde(default)]
    #[param(default = 0.0)]
    pub decode_moe_row_ms: f64,
    #[serde(default)]
    #[param(default = 0.0)]
    pub kv_attn_scale: f64,
    #[serde(default)]
    #[param(default = 0.0)]
    pub global_layer_extra_ms: f64,
    #[serde(default)]
    #[param(default = 0.0)]
    pub decode_layer_overhead_ms: f64,
    /// Speculative selector only: verify-step excess over a 1-token decode step
    /// and the drafter per step (ms).
    #[serde(default)]
    #[param(default = 0.0)]
    pub verify_extra_ms: f64,
    #[serde(default)]
    #[param(default = 0.0)]
    pub drafter_ms: f64,
    #[serde(default)]
    #[param(default = 0.0)]
    pub global_prefill_fixed_ms: f64,
    #[serde(default)]
    #[param(default = 0.0)]
    pub local_prefill_fixed_ms: f64,
    /// Global CP prefill attention overhead (j51 KV-parallel: 1.45).
    #[serde(default = "default_ergo_cp_prefill_overhead")]
    #[param(default = 1.45)]
    pub cp_prefill_overhead: f64,
    /// All-to-all time over an all-gather of the same per-rank bytes (estimate).
    #[serde(default = "default_ergo_a2a_factor")]
    #[param(default = 1.0)]
    pub a2a_factor: f64,
    #[serde(default)]
    #[param(string, default = "layer", choices = GLM53_NEURON_REGION_GRANULARITIES, cache_key)]
    pub region_granularity: Glm53NeuronRegionGranularity,
    #[serde(default = "default_glm53_neuron_block_layers")]
    #[param(default = 4, cache_key)]
    pub block_layers: u32,
    #[serde(default = "default_glm53_neuron_true")]
    #[param(default = true, cache_key)]
    pub spmd_padding: bool,
    /// f_g on decode-side compute leaves; omitted = the GLM R18 fit (1.1052).
    #[serde(default)]
    pub region_device_factor: Option<f64>,
    /// f_g on prefill compute leaves; omitted = the GLM R18 fit (1.53).
    #[serde(default)]
    pub prefill_device_factor: Option<f64>,
    #[serde(default)]
    pub region_host_ms: Option<f64>,
    #[serde(default = "default_ergo_region_gap_ms")]
    #[param(default = 0.05)]
    pub region_gap_ms: f64,
    #[serde(default = "default_glm53_neuron_forward_overhead_ms")]
    #[param(default = 2.0)]
    pub forward_overhead_ms: f64,
    #[serde(default = "default_glm53_neuron_step_overhead_ms")]
    #[param(default = 0.12)]
    pub step_overhead_ms: f64,
    /// Scales every host constant (GLM R18 fit: 0.28).
    #[serde(default = "default_ergo_host_time_scale")]
    #[param(default = 0.28)]
    pub host_time_scale: f64,
    #[serde(default = "default_glm53_neuron_prefill_buckets")]
    pub prefill_buckets: Vec<u32>,
    #[serde(default = "default_ergo_decode_buckets")]
    pub decode_buckets: Vec<u32>,
    /// Compiled context buckets; empty = bucket-free paged kernels.
    #[serde(default)]
    pub context_buckets: Vec<u32>,
    #[serde(default = "default_glm53_neuron_hbm_per_core_gb")]
    #[param(default = 25.769803776)]
    pub hbm_per_core_gb: f64,
    #[serde(default = "default_ergo_hbm_reserve_gb")]
    #[param(default = 2.5)]
    pub hbm_reserve_gb: f64,
    /// Expert block-scale bytes per FP8 weight byte (1/32 = MXFP4 blocks kept).
    #[serde(default = "default_ergo_expert_scale_overhead")]
    #[param(default = 0.000732421875)]
    pub expert_scale_overhead: f64,
    #[serde(default)]
    #[param(default = false)]
    pub embed_on_host: bool,
    /// attn_tp > 8: split a KV head's global KV by context over its ranks
    /// instead of replicating it.
    #[serde(default = "default_glm53_neuron_true")]
    #[param(default = true, cache_key)]
    pub kv_split: bool,
    /// Pooled (CP) partitions: cut each prefill chunk into one sequence-parallel
    /// piece per DP group (the worker's chunk is then the whole step's).
    #[serde(default)]
    #[param(default = false, cache_key)]
    pub prefill_split: bool,
    /// lm_head / embedding vocab-sharded over the world (else over attn_tp).
    #[serde(default = "default_glm53_neuron_true")]
    #[param(default = true, cache_key)]
    pub lm_world: bool,
    #[serde(default = "default_ergo_est")]
    pub proj_impls: Vec<String>,
    #[serde(default = "default_ergo_est")]
    pub decode_impls: Vec<String>,
    #[serde(default = "default_ergo_est")]
    pub prefill_impls: Vec<String>,
    #[serde(default = "default_ergo_est")]
    pub moe_impls: Vec<String>,
    #[serde(default = "default_ergo_est")]
    pub dense_ffn_impls: Vec<String>,
    #[serde(default = "default_ergo_est")]
    pub lm_head_impls: Vec<String>,
    #[serde(default = "default_ergo_est")]
    pub embed_impls: Vec<String>,
    /// What-if device scales, `kind=factor` or `kind@min_rows=factor` (kinds:
    /// gqa_proj, attn, attn_local, attn_global, moe_partial, shared_expert,
    /// dense_ffn_partial, lm_head, embed, all_gather, reduce_scatter, all_to_all).
    #[serde(default)]
    pub kind_time_scale: Vec<String>,
}

/// The captured GLM-5.3-Flash deployment ran `--enable-expert-parallel`.
const fn default_glm53_flash_enable_expert_parallel() -> bool {
    true
}

const fn default_glm53_flash_mla_layout_copies() -> bool {
    true
}

/// vLLM's default `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` (`vllm/envs.py`).
const fn default_glm53_flash_indexer_max_logits_mb() -> u32 {
    512
}

/// A speculative GLM must actually run its MTP layer, so unlike the ordinary
/// selector it cannot default to `off`.
const fn default_glm52_speculative_mtp_mode() -> Glm52MtpMode {
    Glm52MtpMode::IndexShare
}

/// Default to the measured Spec5 workload; depth remains an execution choice.
const fn default_glm52_draft_tokens() -> u32 {
    5
}

/// The DFlash2 checkpoint's own block size is 8: one bonus token plus seven
/// drafted positions.
const fn default_dflash2_draft_tokens() -> u32 {
    7
}

/// DeepSeek-V4.1-Flash's `dspark_block_size`.
const fn default_dspark_draft_tokens() -> u32 {
    5
}

/// `sliding_window` in the DFlash2 draft checkpoint.
const fn default_dflash2_sliding_window() -> u32 {
    2048
}

/// Iteration-wise arch provider. Sharding parameters live only on the variants
/// that consume them (provider-first: select the arch, then it exposes its own
/// params).
#[derive(Debug, Clone, Deserialize, ProviderSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum IterArchSel {
    /// Exact text-only Qwen3.6-35B-A3B FP8 execution graph on one local H200.
    /// TP1/EP1 are architectural invariants, so this selector exposes no
    /// sharding parameters — but routing is not a sharding parameter. Every
    /// expert lives on the one GPU, which removes dispatch/combine traffic, not
    /// the grouped GEMM's dependence on how many tokens each expert draws: skew
    /// leaves the total token-expert selections unchanged while redistributing
    /// them into fuller and emptier groups.
    Qwen36Local {
        #[serde(flatten)]
        model: ModelSpec,
        #[serde(default)]
        #[param(string, default = "uniform", choices = MARGINAL_ROUTING_KINDS, cache_key)]
        routing: RoutingKind,
        #[serde(default)]
        #[param(cache_key)]
        routing_seed: Option<u64>,
        #[serde(default)]
        #[param(cache_key)]
        expert_popularity_file: Option<String>,
    },
    Llama3Dense {
        #[serde(flatten)]
        model: ModelSpec,
    },
    /// Megatron TP over dense Llama 3. `tp_size` must divide the KV heads (8).
    Llama3DenseTp {
        #[serde(flatten)]
        model: ModelSpec,
        /// Tensor parallelism size.
        #[param(default = 2, cache_key)]
        tp_size: u16,
    },
    Llama3DpAttnTpFfn {
        #[serde(flatten)]
        model: ModelSpec,
        /// Attention tensor-parallelism size (heads sharded across these ranks).
        /// DP groups = `ffn_tp_size / attn_tp_size`.
        #[param(default = 4, cache_key)]
        attn_tp_size: u16,
        /// FFN tensor-parallelism size (hidden/intermediate sharded; spans the
        /// whole replica).
        #[param(default = 8, cache_key)]
        ffn_tp_size: u16,
    },
    Qwen3MoeDpAttnEpFfn {
        #[serde(flatten)]
        model: ModelSpec,
        /// Attention tensor-parallelism size (heads sharded across these ranks).
        /// `num_dp_groups = ep_size / attn_tp_size`.
        #[param(default = 4, cache_key)]
        attn_tp_size: u16,
        /// Expert-parallelism size (FFN expert ranks; spans the whole replica).
        #[param(default = 8, cache_key)]
        ep_size: u16,
        /// `ReplicatedHeadParallel` residing-group size on the FFN side
        /// (drives whether the L2 MoE combine bcast/fanout legs are non-zero).
        #[param(default = 1, cache_key)]
        hp_size: u16,
        /// NVLink-domain size — partitions `ep_size` ranks into NVL domains
        /// for the intra/inter split of MoE dispatch/combine.
        #[param(default = 8, cache_key)]
        nvl_num_gpu: u16,
        /// Expert routing distribution: `uniform` (default) spreads load evenly;
        /// `random` draws a deterministic pseudo-random skew seeded by
        /// `routing_seed`; `popularity` loads `expert_popularity_file`.
        /// Drives the L2 MoE dispatch/combine `BottleneckCurve`
        /// and the L3 grouped-GEMM `local_ppm` shards. Omitted → `uniform`.
        #[serde(default)]
        #[param(string, default = "uniform", choices = MARGINAL_ROUTING_KINDS, cache_key)]
        routing: RoutingKind,
        /// Seed for `routing = random` (ignored for `uniform`). Fixed so a run is
        /// reproducible (the throughput golden is bit-identical); vary it to
        /// sample a different random skew.
        #[serde(default)]
        #[param(cache_key)]
        routing_seed: Option<u64>,
        /// Optional measured expert-popularity JSON. Its all-layer expert
        /// totals replace the synthetic routing distribution and are split
        /// into one raw `local_ppm` shard per EP rank. The homogeneous iter-wise
        /// arch intentionally uses one aggregate snapshot for every layer.
        #[serde(default)]
        #[param(cache_key)]
        expert_popularity_file: Option<String>,
    },
    /// Native FP8 Qwen recipe: per-token/group quantized dense projections,
    /// DeepGEMM expert kernels, and ServingStudioSim's P2P EP dispatch/combine graph.
    Qwen3MoeFp8DpAttnEpFfn {
        #[serde(flatten)]
        model: ModelSpec,
        #[param(default = 4, cache_key)]
        attn_tp_size: u16,
        #[param(default = 8, cache_key)]
        ep_size: u16,
        #[param(default = 1, cache_key)]
        hp_size: u16,
        #[param(default = 8, cache_key)]
        nvl_num_gpu: u16,
        #[serde(default)]
        #[param(string, default = "uniform", choices = MARGINAL_ROUTING_KINDS, cache_key)]
        routing: RoutingKind,
        #[serde(default)]
        #[param(cache_key)]
        routing_seed: Option<u64>,
        #[serde(default)]
        #[param(cache_key)]
        expert_popularity_file: Option<String>,
    },
    /// Alignment-only Qwen recipe matching the target vLLM execution path:
    /// FlashInfer/TensorRT-LLM block-scale expert GEMMs plus local finalize and
    /// an EP all-reduce. The generic Qwen tag above intentionally retains
    /// ServingStudioSim's original DeepGEMM + P2P communication recipe.
    Qwen3VllmMoeDpAttnEpFfn {
        #[serde(flatten)]
        model: ModelSpec,
        #[param(default = 4, cache_key)]
        attn_tp_size: u16,
        #[param(default = 8, cache_key)]
        ep_size: u16,
        #[param(default = 1, cache_key)]
        hp_size: u16,
        #[param(default = 8, cache_key)]
        nvl_num_gpu: u16,
        #[serde(default)]
        #[param(string, default = "uniform", choices = MARGINAL_ROUTING_KINDS, cache_key)]
        routing: RoutingKind,
        #[serde(default)]
        #[param(cache_key)]
        routing_seed: Option<u64>,
        #[serde(default)]
        #[param(cache_key)]
        expert_popularity_file: Option<String>,
    },
    /// DeepSeek-V4-Flash-0731 at vLLM's physical kernel boundaries. EP4 and
    /// local attention DP4 are checkpoint/deployment invariants.
    DeepseekV4Vllm {
        #[serde(flatten)]
        model: ModelSpec,
        #[serde(default)]
        #[param(string, default = "uniform", choices = MARGINAL_ROUTING_KINDS, cache_key)]
        routing: RoutingKind,
        #[serde(default)]
        #[param(cache_key)]
        routing_seed: Option<u64>,
        #[serde(default)]
        #[param(cache_key)]
        expert_popularity_file: Option<String>,
    },
    /// The same physical DeepSeek kernels with each source-level parallel
    /// region serialized. This is an explicit alignment counterfactual, not a
    /// hidden runtime knob on the production selector.
    DeepseekV4VllmSerialStreams {
        #[serde(flatten)]
        model: ModelSpec,
        #[serde(default)]
        #[param(string, default = "uniform", choices = MARGINAL_ROUTING_KINDS, cache_key)]
        routing: RoutingKind,
        #[serde(default)]
        #[param(cache_key)]
        routing_seed: Option<u64>,
        #[serde(default)]
        #[param(cache_key)]
        expert_popularity_file: Option<String>,
    },
    /// DeepSeek-V4.1-Flash at vLLM's physical kernel boundaries on B200: TP4
    /// attention and EP4 experts over the same four ranks (deployment
    /// invariants). Routed demand normally comes from the capture's token
    /// corpus (`routing = corpus`), the demand its MoE rows were profiled on.
    DeepseekV41Vllm {
        #[serde(flatten)]
        model: ModelSpec,
        #[serde(default)]
        #[param(string, default = "uniform", choices = ROUTING_KINDS, cache_key)]
        routing: RoutingKind,
        #[serde(default)]
        #[param(cache_key)]
        routing_seed: Option<u64>,
        #[serde(default)]
        #[param(cache_key)]
        expert_popularity_file: Option<String>,
        /// Recorded per-token expert routes from a `token_corpus` pass, as a
        /// manifest path. Requires `routing = corpus`. All 40 routed layers
        /// share one binding over the corpus's layer axis.
        #[serde(default)]
        #[param(cache_key)]
        token_corpus_file: Option<String>,
        /// vLLM `--max-model-len`: the longest request, and the extent the
        /// FlashMLA prefill planner sizes its compressed-KV workspace for.
        /// Omitted, the checkpoint's `max_position_embeddings` (1048576), as
        /// vLLM defaults it; anything larger is refused.
        #[serde(default)]
        #[param(cache_key)]
        max_model_len: Option<u32>,
        /// vLLM's decoder SWA bounded replay (`swa_bounded_replay`, on by
        /// default): on eager steps and large PIECEWISE steps the layers from
        /// the last KV source on run only each request's last
        /// `sliding_window` rows. `false` is the counterfactual without it.
        #[serde(default = "default_decoder_swa_bounded_replay")]
        #[param(default = true, cache_key)]
        decoder_swa_bounded_replay: bool,
        /// vLLM `--max-num-batched-tokens` (the chunk size): the FlashMLA
        /// prefill workspace identity of the mega attention.
        #[serde(default = "default_deepseek_v41_max_num_batched_tokens")]
        #[param(default = 2048, cache_key)]
        max_num_batched_tokens: u32,
        /// vLLM `--cudagraph-capture-sizes`: the PIECEWISE token sizes (the
        /// last one is the capture limit); the FULL decode graphs' request
        /// counts derive from them and `max_num_seqs` 64 as vLLM's MRV2
        /// runner does. Omitted: vLLM's default list up to 2048. Empty: eager.
        #[serde(default = "default_deepseek_v41_cudagraph_capture_sizes")]
        cudagraph_capture_sizes: Vec<u32>,
    },
    /// DeepSeek-V4.1-Flash under vLLM DP4 attention + EP4 experts on B200
    /// (`--data-parallel-size 4 --enable-expert-parallel`, TP1): every rank
    /// its own engine with its own batch and KV; attention, Engram, shared
    /// expert and the full-vocabulary lm_head at TP1, the routed experts
    /// behind an MXFP8 all-gatherv and a bf16 reduce-scatterv.
    DeepseekV41VllmDpAttnEpMoe {
        #[serde(flatten)]
        model: ModelSpec,
        #[serde(default)]
        #[param(string, default = "uniform", choices = ROUTING_KINDS, cache_key)]
        routing: RoutingKind,
        #[serde(default)]
        #[param(cache_key)]
        routing_seed: Option<u64>,
        #[serde(default)]
        #[param(cache_key)]
        expert_popularity_file: Option<String>,
        /// Recorded per-token expert routes from a `token_corpus` pass, as a
        /// manifest path. Requires `routing = corpus`.
        #[serde(default)]
        #[param(cache_key)]
        token_corpus_file: Option<String>,
        /// vLLM `--max-model-len`, as for `deepseek_v41_vllm`.
        #[serde(default)]
        #[param(cache_key)]
        max_model_len: Option<u32>,
        /// vLLM's decoder SWA bounded replay, as for `deepseek_v41_vllm`;
        /// the DP ranks replay together.
        #[serde(default = "default_decoder_swa_bounded_replay")]
        #[param(default = true, cache_key)]
        decoder_swa_bounded_replay: bool,
        /// vLLM `--max-num-batched-tokens` per rank, as for `deepseek_v41_vllm`.
        #[serde(default = "default_deepseek_v41_max_num_batched_tokens")]
        #[param(default = 2048, cache_key)]
        max_num_batched_tokens: u32,
        /// vLLM `--cudagraph-capture-sizes` per rank, as for
        /// `deepseek_v41_vllm`. Omitted: vLLM's default list up to 2048.
        /// Empty: eager.
        #[serde(default = "default_deepseek_v41_cudagraph_capture_sizes")]
        cudagraph_capture_sizes: Vec<u32>,
    },
    /// The same DeepSeek-V4.1 kernels with the gated side streams (stage-A
    /// input projections, the compressor aux stream, the shared expert)
    /// serialized; the Engram lookups keep racing the main path. An explicit
    /// alignment counterfactual, not a runtime knob on the production selector.
    DeepseekV41VllmSerialStreams {
        #[serde(flatten)]
        model: ModelSpec,
        #[serde(default)]
        #[param(string, default = "uniform", choices = ROUTING_KINDS, cache_key)]
        routing: RoutingKind,
        #[serde(default)]
        #[param(cache_key)]
        routing_seed: Option<u64>,
        #[serde(default)]
        #[param(cache_key)]
        expert_popularity_file: Option<String>,
        #[serde(default)]
        #[param(cache_key)]
        token_corpus_file: Option<String>,
        /// vLLM `--max-model-len`: the longest request, and the extent the
        /// FlashMLA prefill planner sizes its compressed-KV workspace for.
        /// Omitted, the checkpoint's `max_position_embeddings` (1048576), as
        /// vLLM defaults it; anything larger is refused.
        #[serde(default)]
        #[param(cache_key)]
        max_model_len: Option<u32>,
        /// vLLM's decoder SWA bounded replay (`swa_bounded_replay`, on by
        /// default): on eager steps and large PIECEWISE steps the layers from
        /// the last KV source on run only each request's last
        /// `sliding_window` rows. `false` is the counterfactual without it.
        #[serde(default = "default_decoder_swa_bounded_replay")]
        #[param(default = true, cache_key)]
        decoder_swa_bounded_replay: bool,
        /// vLLM `--max-num-batched-tokens` (the chunk size): the FlashMLA
        /// prefill workspace identity of the mega attention.
        #[serde(default = "default_deepseek_v41_max_num_batched_tokens")]
        #[param(default = 2048, cache_key)]
        max_num_batched_tokens: u32,
        /// vLLM `--cudagraph-capture-sizes`: the PIECEWISE token sizes (the
        /// last one is the capture limit); the FULL decode graphs' request
        /// counts derive from them and `max_num_seqs` 64 as vLLM's MRV2
        /// runner does. Omitted: vLLM's default list up to 2048. Empty: eager.
        #[serde(default = "default_deepseek_v41_cudagraph_capture_sizes")]
        cudagraph_capture_sizes: Vec<u32>,
    },
    /// The DeepSeek-V4.1 target driven by its **DSpark** proposer
    /// (`--speculative-config {"method":"dspark"}`): three SWA-only draft
    /// layers drafting a `draft_tokens` block in one pass, then that many
    /// sequential Markov steps. TP4 attention + EP4 experts as the target.
    DeepseekV41VllmDspark {
        #[serde(flatten)]
        model: ModelSpec,
        /// Target routing; the draft MoE routes uniformly (no capture).
        #[serde(default)]
        #[param(string, default = "uniform", choices = ROUTING_KINDS, cache_key)]
        routing: RoutingKind,
        #[serde(default)]
        #[param(cache_key)]
        routing_seed: Option<u64>,
        #[serde(default)]
        #[param(cache_key)]
        expert_popularity_file: Option<String>,
        /// Target per-token routes (`routing = corpus`), recorded at the
        /// verify width when available.
        #[serde(default)]
        #[param(cache_key)]
        token_corpus_file: Option<String>,
        /// vLLM `--max-model-len`, as for `deepseek_v41_vllm`.
        #[serde(default)]
        #[param(cache_key)]
        max_model_len: Option<u32>,
        /// Positions drafted per request: must equal `dspark_block_size`.
        #[serde(default = "default_dspark_draft_tokens")]
        #[param(default = 5, cache_key)]
        draft_tokens: u32,
        /// Decoder SWA bounded replay of the target, as for `deepseek_v41_vllm`.
        #[serde(default = "default_decoder_swa_bounded_replay")]
        #[param(default = true, cache_key)]
        decoder_swa_bounded_replay: bool,
        /// vLLM `--max-num-batched-tokens`, as for `deepseek_v41_vllm`.
        #[serde(default = "default_deepseek_v41_max_num_batched_tokens")]
        #[param(default = 2048, cache_key)]
        max_num_batched_tokens: u32,
        /// vLLM `--cudagraph-capture-sizes`, as for `deepseek_v41_vllm`; the
        /// FULL verify and draft graphs' request counts derive from it at the
        /// verify width. Omitted: vLLM's default list up to 2048. Empty: eager.
        #[serde(default = "default_deepseek_v41_cudagraph_capture_sizes")]
        cudagraph_capture_sizes: Vec<u32>,
    },
    /// [`DeepseekV41VllmDspark`] over the DP4 target
    /// (`deepseek_v41_vllm_dp_attn_ep_moe`): rank-local sampler and proposer
    /// edges, draft layers as DP layers with the EP-sharded draft MoE.
    /// The DeepSeek-V4.1 target driven by its **DSpark** proposer
    /// (`--speculative-config {"method":"dspark"}`): three SWA-only draft
    /// layers drafting a `draft_tokens` block in one pass, then that many
    /// sequential Markov steps. TP4 attention + EP4 experts as the target.
    DeepseekV41VllmDpAttnEpMoeDspark {
        #[serde(flatten)]
        model: ModelSpec,
        /// Target routing; the draft MoE routes uniformly (no capture).
        #[serde(default)]
        #[param(string, default = "uniform", choices = ROUTING_KINDS, cache_key)]
        routing: RoutingKind,
        #[serde(default)]
        #[param(cache_key)]
        routing_seed: Option<u64>,
        #[serde(default)]
        #[param(cache_key)]
        expert_popularity_file: Option<String>,
        /// Target per-token routes (`routing = corpus`), recorded at the
        /// verify width when available.
        #[serde(default)]
        #[param(cache_key)]
        token_corpus_file: Option<String>,
        /// vLLM `--max-model-len`, as for `deepseek_v41_vllm`.
        #[serde(default)]
        #[param(cache_key)]
        max_model_len: Option<u32>,
        /// Positions drafted per request: must equal `dspark_block_size`.
        #[serde(default = "default_dspark_draft_tokens")]
        #[param(default = 5, cache_key)]
        draft_tokens: u32,
        /// Decoder SWA bounded replay of the target, as for `deepseek_v41_vllm`.
        #[serde(default = "default_decoder_swa_bounded_replay")]
        #[param(default = true, cache_key)]
        decoder_swa_bounded_replay: bool,
        /// vLLM `--max-num-batched-tokens`, as for `deepseek_v41_vllm`.
        #[serde(default = "default_deepseek_v41_max_num_batched_tokens")]
        #[param(default = 2048, cache_key)]
        max_num_batched_tokens: u32,
        /// vLLM `--cudagraph-capture-sizes`, as for `deepseek_v41_vllm`; the
        /// FULL verify and draft graphs' request counts derive from it at the
        /// verify width. Omitted: vLLM's default list up to 2048. Empty: eager.
        #[serde(default = "default_deepseek_v41_cudagraph_capture_sizes")]
        cudagraph_capture_sizes: Vec<u32>,
    },
    /// GLM-5.2's aligned vLLM execution graph with local TP1 attention and
    /// expert parallelism across the replica.
    Glm52VllmDsaMoe {
        #[serde(flatten)]
        model: ModelSpec,
        /// Expert-parallel ranks and independent local-attention DP groups.
        #[serde(default = "default_glm52_parallel_size")]
        #[param(default = 8, cache_key)]
        ep_size: u16,
        /// NVLink-domain size for the MoE dispatch/combine split.
        #[serde(default = "default_glm52_parallel_size")]
        #[param(default = 8, cache_key)]
        nvl_num_gpu: u16,
        /// Expert routing distribution used by dispatch/combine.
        #[serde(default)]
        #[param(string, default = "uniform", choices = MARGINAL_ROUTING_KINDS, cache_key)]
        routing: RoutingKind,
        /// Seed for `routing = random`; ignored for uniform routing.
        #[serde(default)]
        #[param(cache_key)]
        routing_seed: Option<u64>,
        /// Optional MTP proposer work: off, full-index step 0, or a later
        /// IndexShare step.
        #[serde(default)]
        #[param(string, default = "off", choices = GLM52_MTP_MODES, cache_key)]
        mtp_mode: Glm52MtpMode,
        /// Measured per-expert popularity from a profile pass. Requires
        /// `routing = popularity`; uniform/random routing cannot carry a profile.
        #[serde(default)]
        #[param(cache_key)]
        expert_popularity_file: Option<String>,
    },
    /// B200 execution graph for NVIDIA's GLM-5.2 NVFP4 checkpoint. Tensor and
    /// expert parallelism share one rank group, as observed in vLLM.
    Glm52VllmNvfp4DsaMoe {
        #[serde(flatten)]
        model: ModelSpec,
        /// Shared tensor/expert-parallel rank count.
        #[serde(default = "default_glm52_nvfp4_parallel_size")]
        #[param(default = 4, cache_key)]
        ep_size: u16,
        #[serde(default = "default_glm52_nvfp4_parallel_size")]
        #[param(default = 4, cache_key)]
        nvl_num_gpu: u16,
        /// Configured context cap and padded DSA-logits row stride.
        #[serde(default = "default_glm52_nvfp4_max_model_len")]
        #[param(default = 1048576, cache_key)]
        max_model_len: u32,
        #[serde(default)]
        #[param(string, default = "uniform", choices = ROUTING_KINDS, cache_key)]
        routing: RoutingKind,
        #[serde(default)]
        #[param(cache_key)]
        routing_seed: Option<u64>,
        #[serde(default)]
        #[param(string, default = "off", choices = GLM52_MTP_MODES, cache_key)]
        mtp_mode: Glm52MtpMode,
        #[serde(default)]
        #[param(cache_key)]
        expert_popularity_file: Option<String>,
        /// Recorded per-token expert routes from a `token_corpus` pass, as
        /// a manifest path. Requires `routing = corpus`. One artifact covers
        /// every routed layer, so the body MoE and the MTP MoE read slices
        /// of it rather than separate files.
        #[serde(default)]
        #[param(cache_key)]
        token_corpus_file: Option<String>,
    },
    /// [`Self::Glm52VllmNvfp4DsaMoe`]'s kernels under data-parallel attention
    /// and expert-parallel MoE (vLLM `--data-parallel-size ep_size
    /// --enable-expert-parallel`, TP1). Every GPU is its own engine with its
    /// own batch and KV; attention, dense FFN, shared expert and lm_head run
    /// whole on each GPU's tokens, and only the routed experts are sharded,
    /// behind an NVFP4 all-gather and a bf16 reduce-scatter. MTP is not run.
    /// GLM-5.3 NVFP4 is the same graph.
    Glm52VllmNvfp4DpAttnDsaMoe {
        #[serde(flatten)]
        model: ModelSpec,
        /// Data-parallel attention ranks, which are also the expert-parallel
        /// group: one GPU each.
        #[serde(default = "default_glm52_nvfp4_parallel_size")]
        #[param(default = 4, cache_key)]
        ep_size: u16,
        #[serde(default = "default_glm52_nvfp4_parallel_size")]
        #[param(default = 4, cache_key)]
        nvl_num_gpu: u16,
        /// Configured context cap and padded DSA-logits row stride.
        #[serde(default = "default_glm52_nvfp4_max_model_len")]
        #[param(default = 1048576, cache_key)]
        max_model_len: u32,
        #[serde(default)]
        #[param(string, default = "uniform", choices = ROUTING_KINDS, cache_key)]
        routing: RoutingKind,
        #[serde(default)]
        #[param(cache_key)]
        routing_seed: Option<u64>,
        /// Measured per-expert popularity captured at the same
        /// `expert_parallel_size`. Requires `routing = popularity`.
        #[serde(default)]
        #[param(cache_key)]
        expert_popularity_file: Option<String>,
        /// Recorded per-token expert routes from a `token_corpus` pass, as a
        /// manifest path. Requires `routing = corpus`. Only the body slice is
        /// read: no MTP layer runs.
        #[serde(default)]
        #[param(cache_key)]
        token_corpus_file: Option<String>,
        /// vLLM's CUDA-graph capture sizes. When the busiest DP rank's tokens
        /// fit a captured size, every rank pads to that graph and every
        /// kernel outside the attention graph break runs on the padded rows.
        /// Empty: every step runs eager, unpadded.
        #[serde(default)]
        cudagraph_capture_sizes: Vec<u32>,
    },
    /// [`Self::Glm52VllmNvfp4DsaMoe`]'s kernels under pure pipeline
    /// parallelism. Each of `pp_size` stages is one GPU running a contiguous
    /// layer range (vLLM's `get_pp_indices`) at EP1: every head and expert is
    /// local, so a stage has no collective. MTP is not run. GLM-5.3 NVFP4 is
    /// the same graph. Runs only under deployment `pp`.
    Glm52VllmNvfp4PpDsaMoe {
        #[serde(flatten)]
        model: ModelSpec,
        /// Pipeline stages, one GPU each.
        #[param(cache_key)]
        pp_size: u16,
        /// Configured context cap and padded DSA-logits row stride.
        #[serde(default = "default_glm52_nvfp4_max_model_len")]
        #[param(default = 1048576, cache_key)]
        max_model_len: u32,
        #[serde(default)]
        #[param(string, default = "uniform", choices = ROUTING_KINDS, cache_key)]
        routing: RoutingKind,
        #[serde(default)]
        #[param(cache_key)]
        routing_seed: Option<u64>,
        /// Measured per-expert popularity captured at EP1 (one rank owns all
        /// 256 experts). Requires `routing = popularity`.
        #[serde(default)]
        #[param(cache_key)]
        expert_popularity_file: Option<String>,
        /// Recorded per-token expert routes from a `token_corpus` pass, as a
        /// manifest path. Requires `routing = corpus`. Only the body slice is
        /// read: a stage runs no MTP layer.
        #[serde(default)]
        #[param(cache_key)]
        token_corpus_file: Option<String>,
    },
    /// [`Self::Glm52VllmNvfp4DsaMoe`] driving its MTP layer as a real drafter:
    /// one target verify pass over `draft_tokens + 1` rows per decode request,
    /// then `draft_tokens` draft passes.
    ///
    /// A separate selector because it builds a different model type, not the
    /// same one with speculation switched on — the two compile different cost
    /// trees, so nothing can read one's cost log as the other's. It pairs only
    /// with the `speculative` worker.
    Glm52VllmNvfp4DsaMoeSpeculative {
        #[serde(flatten)]
        model: ModelSpec,
        /// Shared tensor/expert-parallel rank count.
        #[serde(default = "default_glm52_nvfp4_parallel_size")]
        #[param(default = 4, cache_key)]
        ep_size: u16,
        #[serde(default = "default_glm52_nvfp4_parallel_size")]
        #[param(default = 4, cache_key)]
        nvl_num_gpu: u16,
        /// Configured context cap and padded DSA-logits row stride.
        #[serde(default = "default_glm52_nvfp4_max_model_len")]
        #[param(default = 1048576, cache_key)]
        max_model_len: u32,
        #[serde(default)]
        #[param(string, default = "uniform", choices = ROUTING_KINDS, cache_key)]
        routing: RoutingKind,
        #[serde(default)]
        #[param(cache_key)]
        routing_seed: Option<u64>,
        /// The draft layer's own execution mode. `off` is rejected here: a
        /// speculative arch with no MTP layer has nothing to draft with.
        #[serde(default = "default_glm52_speculative_mtp_mode")]
        #[param(string, default = "index_share", choices = GLM52_MTP_MODES, cache_key)]
        mtp_mode: Glm52MtpMode,
        /// Candidate positions drafted per request per iteration. Fixes the
        /// verify width at `draft_tokens + 1`, which selects a profiled kernel
        /// shape and so cannot vary per iteration.
        #[serde(default = "default_glm52_draft_tokens")]
        #[param(default = 5, cache_key)]
        draft_tokens: u32,
        #[serde(default)]
        #[param(cache_key)]
        expert_popularity_file: Option<String>,
        /// Recorded per-token expert routes from a `token_corpus` pass, as
        /// a manifest path. Requires `routing = corpus`. One artifact covers
        /// every routed layer, so the body MoE and the MTP MoE read slices
        /// of it rather than separate files.
        #[serde(default)]
        #[param(cache_key)]
        token_corpus_file: Option<String>,
    },
    /// The same GLM target graph driven by a **DFlash2** proposer instead of the
    /// MTP layer.
    ///
    /// The distinction that matters here is not the checkpoint but the drafting
    /// shape: DFlash2 proposes a whole block in one forward pass, so there is no
    /// recurrence to fold and the draft forwards `draft_tokens + 1` rows per
    /// request rather than one. It also carries its own dense checkpoint, so it
    /// routes nothing and has no `mtp_mode`.
    Glm53VllmNvfp4DsaMoeDflash2 {
        #[serde(flatten)]
        model: ModelSpec,
        /// Shared tensor/expert-parallel rank count.
        #[serde(default = "default_glm52_nvfp4_parallel_size")]
        #[param(default = 4, cache_key)]
        ep_size: u16,
        #[serde(default = "default_glm52_nvfp4_parallel_size")]
        #[param(default = 4, cache_key)]
        nvl_num_gpu: u16,
        /// Configured context cap and padded DSA-logits row stride.
        #[serde(default = "default_glm52_nvfp4_max_model_len")]
        #[param(default = 1048576, cache_key)]
        max_model_len: u32,
        #[serde(default)]
        #[param(string, default = "uniform", choices = ROUTING_KINDS, cache_key)]
        routing: RoutingKind,
        #[serde(default)]
        #[param(cache_key)]
        routing_seed: Option<u64>,
        /// Candidate positions drafted per request per iteration. Fixes the
        /// verify width at `draft_tokens + 1`, which selects a profiled kernel
        /// shape and so cannot vary per iteration.
        #[serde(default = "default_dflash2_draft_tokens")]
        #[param(default = 7, cache_key)]
        draft_tokens: u32,
        /// The draft's own attention window. It caps the context each draft
        /// query attends to, not the draft's KV: vLLM allocates those layers as
        /// full attention, so their cache still grows with every token.
        #[serde(default = "default_dflash2_sliding_window")]
        #[param(default = 2048, cache_key)]
        draft_sliding_window: u32,
        #[serde(default)]
        #[param(cache_key)]
        expert_popularity_file: Option<String>,
        /// Recorded per-token target expert routes from a `token_corpus` pass,
        /// as a manifest path. Requires `routing = corpus`. Only the body
        /// slice is read: this target runs no MTP layer.
        #[serde(default)]
        #[param(cache_key)]
        token_corpus_file: Option<String>,
    },
    /// GLM-5.3-Flash FP8 block checkpoint on B200 through the vLLM fork: 34 KDA
    /// + 11 DSA (kpool indexer) layers, 3 dense + 42 MoE FFNs, 4-wide mHC. One
    /// tensor-parallel rank group whose routed experts are either expert- or
    /// tensor-parallel; MTP is not run.
    Glm53FlashVllmFp8KdaDsaMoe {
        #[serde(flatten)]
        model: ModelSpec,
        /// Tensor-parallel rank count: attention heads, the dense FFN and the
        /// shared expert are split over it, and so are the routed experts.
        #[serde(default = "default_glm52_nvfp4_parallel_size")]
        #[param(default = 4, cache_key)]
        tp_size: u16,
        /// vLLM `--enable-expert-parallel`. On, each rank owns
        /// `n_routed_experts / tp_size` whole experts (EP = TP). Off, each rank
        /// owns every expert, sliced to `moe_intermediate_size / tp_size` on
        /// the intermediate axis (MoE TP).
        #[serde(default = "default_glm53_flash_enable_expert_parallel")]
        #[param(default = true, cache_key)]
        enable_expert_parallel: bool,
        /// Configured context cap: the indexer's logits row stride and the
        /// sparse-index page-table extent.
        #[serde(default = "default_glm53_flash_max_model_len")]
        #[param(default = 8192, cache_key)]
        max_model_len: u32,
        #[serde(default)]
        #[param(string, default = "uniform", choices = ROUTING_KINDS, cache_key)]
        routing: RoutingKind,
        #[serde(default)]
        #[param(cache_key)]
        routing_seed: Option<u64>,
        #[serde(default)]
        #[param(cache_key)]
        expert_popularity_file: Option<String>,
        /// Recorded per-token expert routes from a `token_corpus` pass, as a
        /// manifest path. Requires `routing = corpus`.
        #[serde(default)]
        #[param(cache_key)]
        token_corpus_file: Option<String>,
        /// vLLM `--cudagraph-capture-sizes`. The engine pads an iteration's
        /// token count up to the next captured size, and every kernel outside
        /// the attention graph break runs on the padded rows. Empty: no
        /// padding (eager).
        #[serde(default)]
        cudagraph_capture_sizes: Vec<u32>,
        /// The two sparse-MLA layout copies of vLLM fork 3f667d7: the
        /// `q_concat` transpose copy of the absorbed query and the `masked_fill_`
        /// over the attention output. vLLM 04730e8 and later write the query
        /// token-major and fill only under DCP or HiSparse; false models that.
        #[serde(default = "default_glm53_flash_mla_layout_copies")]
        #[param(default = true, cache_key)]
        mla_layout_copies: bool,
        /// vLLM `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB`: the prefill indexer splits
        /// its queries so each MQA-logits call's fp32 `[rows, pools]` matrix
        /// fits this many MiB, and runs logits and top-k once per piece.
        #[serde(default = "default_glm53_flash_indexer_max_logits_mb")]
        #[param(default = 512, cache_key)]
        indexer_max_logits_mb: u32,
    },
    /// [`Self::Glm53FlashVllmFp8KdaDsaMoe`]'s kernels under pure pipeline
    /// parallelism. Each of `pp_size` stages is one GPU running a contiguous
    /// layer range (vLLM's `get_pp_indices`) at TP1 / EP1: every head and
    /// expert is local, so a stage has no collective. Each stage caches only
    /// its own KDA (per request) and DSA (per token) layers; from PP12 a stage
    /// has KDA layers but no DSA layer, which vLLM's hybrid cache rejects. MTP
    /// is not run. Runs only under deployment `pp`.
    Glm53FlashVllmFp8PpKdaDsaMoe {
        #[serde(flatten)]
        model: ModelSpec,
        /// Pipeline stages, one GPU each.
        #[param(cache_key)]
        pp_size: u16,
        /// Configured context cap: the indexer's logits row stride and the
        /// sparse-index page-table extent.
        #[serde(default = "default_glm53_flash_max_model_len")]
        #[param(default = 8192, cache_key)]
        max_model_len: u32,
        #[serde(default)]
        #[param(string, default = "uniform", choices = ROUTING_KINDS, cache_key)]
        routing: RoutingKind,
        #[serde(default)]
        #[param(cache_key)]
        routing_seed: Option<u64>,
        /// Measured per-expert popularity captured at EP1 (one rank owns all
        /// 288 experts). Requires `routing = popularity`.
        #[serde(default)]
        #[param(cache_key)]
        expert_popularity_file: Option<String>,
        /// Recorded per-token expert routes from a `token_corpus` pass, as a
        /// manifest path. Requires `routing = corpus`. Routes are per token, so
        /// a corpus captured at any EP size folds to EP1.
        #[serde(default)]
        #[param(cache_key)]
        token_corpus_file: Option<String>,
        /// vLLM `--cudagraph-capture-sizes`, as for the TP = EP graph. Empty:
        /// no padding (eager).
        #[serde(default)]
        cudagraph_capture_sizes: Vec<u32>,
        /// vLLM `VLLM_PP_LAYER_PARTITION`: layers per stage, `pp_size` counts
        /// summing to 45. Empty: vLLM's default `get_pp_indices` split.
        #[serde(default)]
        layer_partition: Vec<u32>,
        /// The two sparse-MLA layout copies of vLLM fork 3f667d7: the
        /// `q_concat` transpose copy of the absorbed query and the `masked_fill_`
        /// over the attention output. vLLM 04730e8 and later write the query
        /// token-major and fill only under DCP or HiSparse; false models that.
        #[serde(default = "default_glm53_flash_mla_layout_copies")]
        #[param(default = true, cache_key)]
        mla_layout_copies: bool,
        /// vLLM `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB`: the prefill indexer splits
        /// its queries so each MQA-logits call's fp32 `[rows, pools]` matrix
        /// fits this many MiB, and runs logits and top-k once per piece.
        #[serde(default = "default_glm53_flash_indexer_max_logits_mb")]
        #[param(default = 512, cache_key)]
        indexer_max_logits_mb: u32,
    },
    /// [`Self::Glm53FlashVllmFp8KdaDsaMoe`]'s kernels under data-parallel
    /// attention and expert-parallel MoE (vLLM `--data-parallel-size ep_size
    /// --enable-expert-parallel`, TP1). Every GPU is its own engine with its
    /// own batch, KV and KDA state; attention, dense FFN, shared expert and
    /// lm_head run whole on each GPU's tokens, and only the routed experts are
    /// sharded, behind an FP8 all-gather and a bf16 reduce-scatter.
    Glm53FlashVllmFp8DpAttnEpMoe {
        #[serde(flatten)]
        model: ModelSpec,
        /// Data-parallel attention ranks, which are also the expert-parallel
        /// group: one GPU each.
        #[serde(default = "default_glm52_nvfp4_parallel_size")]
        #[param(default = 4, cache_key)]
        ep_size: u16,
        /// Configured context cap: the indexer's logits row stride and the
        /// sparse-index page-table extent.
        #[serde(default = "default_glm53_flash_max_model_len")]
        #[param(default = 8192, cache_key)]
        max_model_len: u32,
        #[serde(default)]
        #[param(string, default = "uniform", choices = ROUTING_KINDS, cache_key)]
        routing: RoutingKind,
        #[serde(default)]
        #[param(cache_key)]
        routing_seed: Option<u64>,
        /// Measured per-expert popularity captured at the same
        /// `expert_parallel_size`. Requires `routing = popularity`.
        #[serde(default)]
        #[param(cache_key)]
        expert_popularity_file: Option<String>,
        /// Recorded per-token expert routes from a `token_corpus` pass, as a
        /// manifest path. Requires `routing = corpus`.
        #[serde(default)]
        #[param(cache_key)]
        token_corpus_file: Option<String>,
        /// vLLM `--cudagraph-capture-sizes`. When every rank's batch fits a
        /// captured size, all ranks pad to the busiest rank's graph; otherwise
        /// they run eager on their own rows. Empty: always eager.
        #[serde(default)]
        cudagraph_capture_sizes: Vec<u32>,
        /// The two sparse-MLA layout copies of vLLM fork 3f667d7: the
        /// `q_concat` transpose copy of the absorbed query and the `masked_fill_`
        /// over the attention output. vLLM 04730e8 and later write the query
        /// token-major and fill only under DCP or HiSparse; false models that.
        #[serde(default = "default_glm53_flash_mla_layout_copies")]
        #[param(default = true, cache_key)]
        mla_layout_copies: bool,
        /// vLLM `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB`: the prefill indexer splits
        /// its queries so each MQA-logits call's fp32 `[rows, pools]` matrix
        /// fits this many MiB, and runs logits and top-k once per piece.
        #[serde(default = "default_glm53_flash_indexer_max_logits_mb")]
        #[param(default = 512, cache_key)]
        indexer_max_logits_mb: u32,
    },
    /// [`Self::Glm53FlashVllmFp8KdaDsaMoe`]'s graph for NVIDIA's ModelOpt NVFP4
    /// checkpoint (`nvidia/GLM-5.3-Flash-NVFP4`): NVFP4 routed experts and
    /// dense FFN, BF16 shared expert; attention and the router as in FP8.
    Glm53FlashVllmNvfp4KdaDsaMoe {
        #[serde(flatten)]
        model: ModelSpec,
        /// Tensor-parallel rank count: attention heads, the dense FFN and the
        /// shared expert are split over it, and so are the routed experts.
        #[serde(default = "default_glm52_nvfp4_parallel_size")]
        #[param(default = 4, cache_key)]
        tp_size: u16,
        /// vLLM `--enable-expert-parallel`. On, each rank owns
        /// `n_routed_experts / tp_size` whole experts (EP = TP). Off, each rank
        /// owns every expert, sliced to `moe_intermediate_size / tp_size` on
        /// the intermediate axis (MoE TP).
        #[serde(default = "default_glm53_flash_enable_expert_parallel")]
        #[param(default = true, cache_key)]
        enable_expert_parallel: bool,
        /// Configured context cap: the indexer's logits row stride and the
        /// sparse-index page-table extent.
        #[serde(default = "default_glm53_flash_max_model_len")]
        #[param(default = 8192, cache_key)]
        max_model_len: u32,
        #[serde(default)]
        #[param(string, default = "uniform", choices = ROUTING_KINDS, cache_key)]
        routing: RoutingKind,
        #[serde(default)]
        #[param(cache_key)]
        routing_seed: Option<u64>,
        #[serde(default)]
        #[param(cache_key)]
        expert_popularity_file: Option<String>,
        /// Recorded per-token expert routes from a `token_corpus` pass, as a
        /// manifest path. Requires `routing = corpus`.
        #[serde(default)]
        #[param(cache_key)]
        token_corpus_file: Option<String>,
        /// vLLM `--cudagraph-capture-sizes`. The engine pads an iteration's
        /// token count up to the next captured size, and every kernel outside
        /// the attention graph break runs on the padded rows. Empty: no
        /// padding (eager).
        #[serde(default)]
        cudagraph_capture_sizes: Vec<u32>,
        /// The two sparse-MLA layout copies of vLLM fork 3f667d7: the
        /// `q_concat` transpose copy of the absorbed query and the `masked_fill_`
        /// over the attention output. vLLM 04730e8 and later write the query
        /// token-major and fill only under DCP or HiSparse; false models that.
        #[serde(default = "default_glm53_flash_mla_layout_copies")]
        #[param(default = true, cache_key)]
        mla_layout_copies: bool,
        /// vLLM `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB`: the prefill indexer splits
        /// its queries so each MQA-logits call's fp32 `[rows, pools]` matrix
        /// fits this many MiB, and runs logits and top-k once per piece.
        #[serde(default = "default_glm53_flash_indexer_max_logits_mb")]
        #[param(default = 512, cache_key)]
        indexer_max_logits_mb: u32,
    },
    /// [`Self::Glm53FlashVllmFp8PpKdaDsaMoe`] for the NVFP4 checkpoint (see
    /// [`Self::Glm53FlashVllmNvfp4KdaDsaMoe`]). Runs only under deployment `pp`.
    Glm53FlashVllmNvfp4PpKdaDsaMoe {
        #[serde(flatten)]
        model: ModelSpec,
        /// Pipeline stages, one GPU each.
        #[param(cache_key)]
        pp_size: u16,
        /// Configured context cap: the indexer's logits row stride and the
        /// sparse-index page-table extent.
        #[serde(default = "default_glm53_flash_max_model_len")]
        #[param(default = 8192, cache_key)]
        max_model_len: u32,
        #[serde(default)]
        #[param(string, default = "uniform", choices = ROUTING_KINDS, cache_key)]
        routing: RoutingKind,
        #[serde(default)]
        #[param(cache_key)]
        routing_seed: Option<u64>,
        /// Measured per-expert popularity captured at EP1 (one rank owns all
        /// 288 experts). Requires `routing = popularity`.
        #[serde(default)]
        #[param(cache_key)]
        expert_popularity_file: Option<String>,
        /// Recorded per-token expert routes from a `token_corpus` pass, as a
        /// manifest path. Requires `routing = corpus`. Routes are per token, so
        /// a corpus captured at any EP size folds to EP1.
        #[serde(default)]
        #[param(cache_key)]
        token_corpus_file: Option<String>,
        /// vLLM `--cudagraph-capture-sizes`, as for the TP = EP graph. Empty:
        /// no padding (eager).
        #[serde(default)]
        cudagraph_capture_sizes: Vec<u32>,
        /// vLLM `VLLM_PP_LAYER_PARTITION`: layers per stage, `pp_size` counts
        /// summing to 45. Empty: vLLM's default `get_pp_indices` split.
        #[serde(default)]
        layer_partition: Vec<u32>,
        /// The two sparse-MLA layout copies of vLLM fork 3f667d7: the
        /// `q_concat` transpose copy of the absorbed query and the `masked_fill_`
        /// over the attention output. vLLM 04730e8 and later write the query
        /// token-major and fill only under DCP or HiSparse; false models that.
        #[serde(default = "default_glm53_flash_mla_layout_copies")]
        #[param(default = true, cache_key)]
        mla_layout_copies: bool,
        /// vLLM `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB`: the prefill indexer splits
        /// its queries so each MQA-logits call's fp32 `[rows, pools]` matrix
        /// fits this many MiB, and runs logits and top-k once per piece.
        #[serde(default = "default_glm53_flash_indexer_max_logits_mb")]
        #[param(default = 512, cache_key)]
        indexer_max_logits_mb: u32,
    },
    /// [`Self::Glm53FlashVllmFp8DpAttnEpMoe`] for the NVFP4 checkpoint (see
    /// [`Self::Glm53FlashVllmNvfp4KdaDsaMoe`]): the routed experts sit behind
    /// an NVFP4 all-gather and a bf16 reduce-scatter.
    Glm53FlashVllmNvfp4DpAttnEpMoe {
        #[serde(flatten)]
        model: ModelSpec,
        /// Data-parallel attention ranks, which are also the expert-parallel
        /// group: one GPU each.
        #[serde(default = "default_glm52_nvfp4_parallel_size")]
        #[param(default = 4, cache_key)]
        ep_size: u16,
        /// Configured context cap: the indexer's logits row stride and the
        /// sparse-index page-table extent.
        #[serde(default = "default_glm53_flash_max_model_len")]
        #[param(default = 8192, cache_key)]
        max_model_len: u32,
        #[serde(default)]
        #[param(string, default = "uniform", choices = ROUTING_KINDS, cache_key)]
        routing: RoutingKind,
        #[serde(default)]
        #[param(cache_key)]
        routing_seed: Option<u64>,
        /// Measured per-expert popularity captured at the same
        /// `expert_parallel_size`. Requires `routing = popularity`.
        #[serde(default)]
        #[param(cache_key)]
        expert_popularity_file: Option<String>,
        /// Recorded per-token expert routes from a `token_corpus` pass, as a
        /// manifest path. Requires `routing = corpus`.
        #[serde(default)]
        #[param(cache_key)]
        token_corpus_file: Option<String>,
        /// vLLM `--cudagraph-capture-sizes`. When every rank's batch fits a
        /// captured size, all ranks pad to the busiest rank's graph; otherwise
        /// they run eager on their own rows. Empty: always eager.
        #[serde(default)]
        cudagraph_capture_sizes: Vec<u32>,
        /// The two sparse-MLA layout copies of vLLM fork 3f667d7: the
        /// `q_concat` transpose copy of the absorbed query and the `masked_fill_`
        /// over the attention output. vLLM 04730e8 and later write the query
        /// token-major and fill only under DCP or HiSparse; false models that.
        #[serde(default = "default_glm53_flash_mla_layout_copies")]
        #[param(default = true, cache_key)]
        mla_layout_copies: bool,
        /// vLLM `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB`: the prefill indexer splits
        /// its queries so each MQA-logits call's fp32 `[rows, pools]` matrix
        /// fits this many MiB, and runs logits and top-k once per piece.
        #[serde(default = "default_glm53_flash_indexer_max_logits_mb")]
        #[param(default = 512, cache_key)]
        indexer_max_logits_mb: u32,
    },
    /// SGLang's B200 NVFP4 launch graph under pure tensor parallelism. Every
    /// rank owns all experts (EP1) and shards the routed intermediate axis by
    /// TP, so there is no expert-parallel or NVLink-domain selector.
    Glm52SglangNvfp4TpDsaMoe {
        #[serde(flatten)]
        model: ModelSpec,
        #[param(cache_key)]
        tp_size: u16,
        /// Configured context cap and padded DSA-logits row stride.
        #[param(cache_key)]
        max_model_len: u32,
        #[serde(default)]
        #[param(string, default = "uniform", choices = ROUTING_KINDS, cache_key)]
        routing: RoutingKind,
        #[serde(default)]
        #[param(cache_key)]
        routing_seed: Option<u64>,
        #[serde(default)]
        #[param(string, default = "off", choices = GLM52_MTP_MODES, cache_key)]
        mtp_mode: Glm52MtpMode,
        #[serde(default)]
        #[param(cache_key)]
        expert_popularity_file: Option<String>,
        /// Recorded per-token expert routes from a `token_corpus` pass, as
        /// a manifest path. Requires `routing = corpus`. One artifact covers
        /// every routed layer, so the body MoE and the MTP MoE read slices
        /// of it rather than separate files.
        #[serde(default)]
        #[param(cache_key)]
        token_corpus_file: Option<String>,
    },
    /// Inkling's ModelOpt NVFP4 checkpoints (`thinkingmachines/Inkling-NVFP4`,
    /// `Inkling-Small-NVFP4`) under the vLLM fork's TP group: TP attention,
    /// dense FFN and sink experts, replicated router, routed experts EP = TP
    /// or MoE TP, and every sublayer closed by the Lamport RS + sconv + AG +
    /// norm call.
    InklingVllmNvfp4RelAttnMoe {
        #[serde(flatten)]
        model: ModelSpec,
        /// Tensor-parallel rank count (at least 2: the Lamport boundary).
        #[serde(default = "default_glm52_nvfp4_parallel_size")]
        #[param(default = 4, cache_key)]
        tp_size: u16,
        /// vLLM `--enable-expert-parallel`. On, each rank owns
        /// `n_routed_experts / tp_size` whole experts (EP = TP). Off, each rank
        /// owns every expert, sliced on the intermediate axis (MoE TP).
        #[serde(default = "default_glm53_flash_enable_expert_parallel")]
        #[param(default = true, cache_key)]
        enable_expert_parallel: bool,
        /// Configured context cap: the global layers' FA4 split count. It is
        /// also part of every attention layer's kernel config, local layers
        /// included (their context axis stops at it), and each request's
        /// context is validated against it.
        #[serde(default = "default_glm53_flash_max_model_len")]
        #[param(default = 8192, cache_key)]
        max_model_len: u32,
        #[serde(default)]
        #[param(string, default = "uniform", choices = ROUTING_KINDS, cache_key)]
        routing: RoutingKind,
        #[serde(default)]
        #[param(cache_key)]
        routing_seed: Option<u64>,
        #[serde(default)]
        #[param(cache_key)]
        expert_popularity_file: Option<String>,
        /// Recorded per-token expert routes from a `token_corpus` pass, as a
        /// manifest path. Requires `routing = corpus`. Its layer axis is the
        /// MoE layers; the BF16-expert layers and the NVFP4 ones each fold
        /// their own slice.
        #[serde(default)]
        #[param(cache_key)]
        token_corpus_file: Option<String>,
        /// vLLM `--cudagraph-capture-sizes`. Every kernel but attention runs
        /// on the token count padded up to the next captured size; attention
        /// on a uniform-decode step runs at the padded request count. The
        /// sizes also decide whether the sink experts overlap the routed call
        /// (FULL-graph decode or eager steps only). Empty: no padding (eager).
        #[serde(default)]
        cudagraph_capture_sizes: Vec<u32>,
    },
    /// MiMo-V2's FP8 checkpoints (`XiaomiMiMo/MiMo-V2.6-Flash-RL`) under
    /// vLLM's TP group: TP attention over global and sliding-window layers
    /// (FA4 DiffKV), replicated router, routed MXFP4 experts EP = TP with BF16
    /// activations, and every TP all-reduce fused with the residual add and
    /// RMSNorm (FlashInfer MNNVL).
    MimoV2VllmFp8SwaMoe {
        #[serde(flatten)]
        model: ModelSpec,
        /// Tensor-parallel rank count; the routed experts are expert-parallel
        /// over the same ranks (`--enable-expert-parallel`).
        #[serde(default = "default_glm52_nvfp4_parallel_size")]
        #[param(default = 4, cache_key)]
        tp_size: u16,
        /// Configured context cap: FA4's split count on a FULL-graph decode
        /// and the context axis top of every attention layer's config. Each
        /// request's context is validated against it.
        #[serde(default = "default_mimo_v2_max_model_len")]
        #[param(default = 131072, cache_key)]
        max_model_len: u32,
        #[serde(default)]
        #[param(string, default = "uniform", choices = ROUTING_KINDS, cache_key)]
        routing: RoutingKind,
        #[serde(default)]
        #[param(cache_key)]
        routing_seed: Option<u64>,
        #[serde(default)]
        #[param(cache_key)]
        expert_popularity_file: Option<String>,
        /// Recorded per-token expert routes from a `token_corpus` pass, as a
        /// manifest path. Requires `routing = corpus`. Its layer axis is the
        /// MoE layers (layer 0's dense MLP has none).
        #[serde(default)]
        #[param(cache_key)]
        token_corpus_file: Option<String>,
        /// vLLM `--cudagraph-capture-sizes` (FULL_AND_PIECEWISE). Every kernel
        /// but attention runs on the token count padded up to the next
        /// captured size; attention on a uniform-decode step runs at the
        /// padded request count from a FULL graph. Empty: no padding, no graphs
        /// (eager).
        #[serde(default)]
        cudagraph_capture_sizes: Vec<u32>,
    },
    /// Qwen3.5-family hybrid decoders (`Qwen3_5ForConditionalGeneration`,
    /// text only) with ModelOpt mixed-precision weights (FP8 per-tensor
    /// attention projections, NVFP4 MLP and lm_head) on one GPU under vLLM:
    /// Gated DeltaNet and gated-GQA layers (FlashInfer trtllm-gen, FP8 KV),
    /// each with a dense SwiGLU MLP. Precisions come from the checkpoint's
    /// `quantization_config`; `fp8` is not read.
    Qwen35VllmNvfp4GdnDense {
        #[serde(flatten)]
        model: ModelSpec,
        /// Configured context cap; each request's context is validated
        /// against it.
        #[serde(default = "default_qwen35_max_model_len")]
        #[param(default = 131072, cache_key)]
        max_model_len: u32,
        /// vLLM `--cudagraph-capture-sizes` (FULL_AND_PIECEWISE). The compiled
        /// pieces run on the token count padded up to the next captured size;
        /// a uniform decode replays a FULL graph, so the GDN core and decode
        /// attention run padded too. Empty: no padding (eager).
        #[serde(default)]
        cudagraph_capture_sizes: Vec<u32>,
    },
    /// Qwen4Exp hybrid decoders (`Qwen4ExpForConditionalGeneration`, text
    /// only; Qwen3.8-Flash-Next) with ModelOpt mixed-precision weights on one
    /// GPU under the vLLM fork, drafting with the checkpoint's MTP layer:
    /// Gated DeltaNet and QSA (sparse GQA with a compressed indexer) layers
    /// joined by hyper-connections, PLE n-gram blocks, NVFP4 routed experts
    /// with a BF16 shared expert, and an FP8-block MTP layer. Precisions come
    /// from the checkpoint's `quantization_config`; `fp8` is not read.
    Qwen4ExpVllmNvfp4GdnQsaMoeSpeculative {
        #[serde(flatten)]
        model: ModelSpec,
        /// Configured context cap; each request's context is validated
        /// against it, and it sizes the QSA top-k and block-table rows.
        #[serde(default = "default_qwen4_exp_max_model_len")]
        #[param(default = 131072, cache_key)]
        max_model_len: u32,
        /// MTP `num_speculative_tokens`: fixes the verify width at
        /// `draft_tokens + 1`, a profiled kernel shape.
        #[serde(default = "default_qwen4_exp_draft_tokens")]
        #[param(default = 3, cache_key)]
        draft_tokens: u32,
        /// vLLM `--kv-cache-dtype` of the QSA KV.
        #[serde(default)]
        #[param(string, default = "fp8", choices = QWEN4_EXP_CACHE_DTYPES, cache_key)]
        kv_cache_dtype: Qwen4ExpCacheDtype,
        /// The QSA indexer's key-cache dtype.
        #[serde(default)]
        #[param(string, default = "fp8", choices = QWEN4_EXP_CACHE_DTYPES, cache_key)]
        indexer_kv_dtype: Qwen4ExpCacheDtype,
        /// Where the PLE n-gram table lives: pinned host memory over UVA
        /// (the fork's CPU offload) or HBM.
        #[serde(default)]
        #[param(string, default = "host_uva", choices = PLE_TABLE_RESIDENCIES, cache_key)]
        ple_table_residency: PleTableResidency,
        #[serde(default)]
        #[param(string, default = "uniform", choices = ROUTING_KINDS, cache_key)]
        routing: RoutingKind,
        #[serde(default)]
        #[param(cache_key)]
        routing_seed: Option<u64>,
        #[serde(default)]
        #[param(cache_key)]
        expert_popularity_file: Option<String>,
        /// Recorded per-token expert routes from a `token_corpus` pass, as a
        /// manifest path. Requires `routing = corpus`. Its layer axis is the
        /// body's MoE layers, then the MTP layer.
        #[serde(default)]
        #[param(cache_key)]
        token_corpus_file: Option<String>,
        /// vLLM `--cudagraph-capture-sizes` (FULL_AND_PIECEWISE). The graph
        /// pieces run on the token count padded up to the next captured size;
        /// a uniform verify step replays a FULL graph, so its eager breaks run
        /// padded too. Empty: no padding (eager).
        #[serde(default)]
        cudagraph_capture_sizes: Vec<u32>,
    },
    /// GLM-5.3-Flash (FP8 checkpoint) on AWS Trainium2 LNC2 logical cores,
    /// served by the glm5-trn2 seed engine: attention DP x TP (KDA and MLA
    /// heads over TP, indexer and latent cache replicated), FFN EP over the
    /// replica, sequence-parallel mHC streams, one compiled region per layer.
    Glm53FlashNeuronFp8 {
        #[serde(flatten)]
        model: ModelSpec,
        #[serde(flatten)]
        neuron: Glm53NeuronSpec,
    },
    /// [`Self::Glm53FlashNeuronFp8`] with an MTP drafter (placeholder: the
    /// engine has no MTP yet; one DSA + MoE layer per draft pass).
    Glm53FlashNeuronFp8Speculative {
        #[serde(flatten)]
        model: ModelSpec,
        #[serde(flatten)]
        neuron: Glm53NeuronSpec,
        /// MTP drafts per step: the verify width is draft_tokens + 1.
        #[serde(default = "default_glm53_neuron_draft_tokens")]
        #[param(default = 3, cache_key)]
        draft_tokens: u32,
    },
    /// Amazon Ergo (FP8 experts, BF16 rest) on AWS Trainium2 LNC2 cores, the
    /// planned ergo-trn2 engine: attention DP x TP, CP for global layers, EP
    /// over the replica (all-gather or all-to-all dispatch). No MTP.
    ErgoNeuronFp8 {
        #[serde(flatten)]
        model: ModelSpec,
        #[serde(flatten)]
        neuron: ErgoNeuronSpec,
    },
    /// [`Self::ErgoNeuronFp8`] with DSPARK speculative decoding (verify rows
    /// spread one per DP group; acceptance from the trace).
    ErgoNeuronFp8Speculative {
        #[serde(flatten)]
        model: ModelSpec,
        #[serde(flatten)]
        neuron: ErgoNeuronSpec,
        #[serde(default = "default_glm53_neuron_draft_tokens")]
        #[param(default = 3, cache_key)]
        draft_tokens: u32,
    },
}

impl IterArchSel {
    /// The model identity/dims this arch operates on (every variant carries it).
    pub fn model(&self) -> &ModelSpec {
        match self {
            Self::Qwen36Local { model, .. }
            | Self::Llama3Dense { model }
            | Self::Llama3DenseTp { model, .. }
            | Self::Llama3DpAttnTpFfn { model, .. }
            | Self::Qwen3MoeDpAttnEpFfn { model, .. }
            | Self::Qwen3MoeFp8DpAttnEpFfn { model, .. }
            | Self::Qwen3VllmMoeDpAttnEpFfn { model, .. }
            | Self::DeepseekV4Vllm { model, .. }
            | Self::DeepseekV4VllmSerialStreams { model, .. }
            | Self::DeepseekV41Vllm { model, .. }
            | Self::DeepseekV41VllmSerialStreams { model, .. }
            | Self::DeepseekV41VllmDspark { model, .. }
            | Self::DeepseekV41VllmDpAttnEpMoeDspark { model, .. }
            | Self::DeepseekV41VllmDpAttnEpMoe { model, .. }
            | Self::Glm52VllmDsaMoe { model, .. }
            | Self::Glm52VllmNvfp4DsaMoe { model, .. }
            | Self::Glm52VllmNvfp4PpDsaMoe { model, .. }
            | Self::Glm52VllmNvfp4DpAttnDsaMoe { model, .. }
            | Self::Glm52VllmNvfp4DsaMoeSpeculative { model, .. }
            | Self::Glm53VllmNvfp4DsaMoeDflash2 { model, .. }
            | Self::Glm53FlashVllmFp8KdaDsaMoe { model, .. }
            | Self::Glm53FlashVllmFp8PpKdaDsaMoe { model, .. }
            | Self::Glm53FlashVllmFp8DpAttnEpMoe { model, .. }
            | Self::Glm53FlashVllmNvfp4KdaDsaMoe { model, .. }
            | Self::Glm53FlashVllmNvfp4PpKdaDsaMoe { model, .. }
            | Self::Glm53FlashVllmNvfp4DpAttnEpMoe { model, .. }
            | Self::Glm52SglangNvfp4TpDsaMoe { model, .. }
            | Self::InklingVllmNvfp4RelAttnMoe { model, .. }
            | Self::MimoV2VllmFp8SwaMoe { model, .. }
            | Self::Qwen35VllmNvfp4GdnDense { model, .. }
            | Self::Qwen4ExpVllmNvfp4GdnQsaMoeSpeculative { model, .. }
            | Self::Glm53FlashNeuronFp8 { model, .. }
            | Self::Glm53FlashNeuronFp8Speculative { model, .. }
            | Self::ErgoNeuronFp8 { model, .. }
            | Self::ErgoNeuronFp8Speculative { model, .. } => model,
        }
    }

    /// The longest request this arch serves, in tokens of context (prompt,
    /// output and any tokens a verify reads ahead): its `max_model_len` where
    /// the arch takes one, else the checkpoint's `max_position_embeddings`, as
    /// vLLM defaults it. Every variant is listed so a new one decides which.
    pub fn max_model_len(&self) -> anyhow::Result<u32> {
        match self {
            Self::Glm52VllmNvfp4DsaMoe { max_model_len, .. }
            | Self::Glm52VllmNvfp4PpDsaMoe { max_model_len, .. }
            | Self::Glm52VllmNvfp4DpAttnDsaMoe { max_model_len, .. }
            | Self::Glm52VllmNvfp4DsaMoeSpeculative { max_model_len, .. }
            | Self::Glm53VllmNvfp4DsaMoeDflash2 { max_model_len, .. }
            | Self::Glm53FlashVllmFp8KdaDsaMoe { max_model_len, .. }
            | Self::Glm53FlashVllmFp8PpKdaDsaMoe { max_model_len, .. }
            | Self::Glm53FlashVllmFp8DpAttnEpMoe { max_model_len, .. }
            | Self::Glm53FlashVllmNvfp4KdaDsaMoe { max_model_len, .. }
            | Self::Glm53FlashVllmNvfp4PpKdaDsaMoe { max_model_len, .. }
            | Self::Glm53FlashVllmNvfp4DpAttnEpMoe { max_model_len, .. }
            | Self::Glm52SglangNvfp4TpDsaMoe { max_model_len, .. }
            | Self::InklingVllmNvfp4RelAttnMoe { max_model_len, .. }
            | Self::MimoV2VllmFp8SwaMoe { max_model_len, .. }
            | Self::Qwen35VllmNvfp4GdnDense { max_model_len, .. }
            | Self::Qwen4ExpVllmNvfp4GdnQsaMoeSpeculative { max_model_len, .. } => {
                Ok(*max_model_len)
            }
            Self::Glm53FlashNeuronFp8 { neuron, .. }
            | Self::Glm53FlashNeuronFp8Speculative { neuron, .. } => Ok(neuron.max_model_len),
            Self::ErgoNeuronFp8 { neuron, .. }
            | Self::ErgoNeuronFp8Speculative { neuron, .. } => Ok(neuron.max_model_len),
            Self::DeepseekV41Vllm {
                model,
                max_model_len,
                ..
            }
            | Self::DeepseekV41VllmSerialStreams {
                model,
                max_model_len,
                ..
            }
            | Self::DeepseekV41VllmDspark {
                model,
                max_model_len,
                ..
            }
            | Self::DeepseekV41VllmDpAttnEpMoeDspark {
                model,
                max_model_len,
                ..
            }
            | Self::DeepseekV41VllmDpAttnEpMoe {
                model,
                max_model_len,
                ..
            } => super::deepseek_v41_vllm::resolve_max_model_len(
                *max_model_len,
                model.max_position_embeddings()?,
            ),
            Self::Qwen36Local { model, .. }
            | Self::Llama3Dense { model }
            | Self::Llama3DenseTp { model, .. }
            | Self::Llama3DpAttnTpFfn { model, .. }
            | Self::Qwen3MoeDpAttnEpFfn { model, .. }
            | Self::Qwen3MoeFp8DpAttnEpFfn { model, .. }
            | Self::Qwen3VllmMoeDpAttnEpFfn { model, .. }
            | Self::DeepseekV4Vllm { model, .. }
            | Self::DeepseekV4VllmSerialStreams { model, .. }
            | Self::Glm52VllmDsaMoe { model, .. } => model.max_position_embeddings(),
        }
    }
}

#[cfg(test)]
mod iter_tests {
    use super::*;

    #[test]
    fn qwen36_local_selector_publishes_only_routing_beyond_the_model() {
        let parsed: IterArchSel = serde_json::from_str(
            r#"{"type":"qwen36_local","model_config":"model/config/qwen3_6_35b_a3b_fp8.json","num_layers":40,"sim_num_layers":4,"fp8":true}"#,
        )
        .expect("qwen36_local selector parses");
        let IterArchSel::Qwen36Local {
            model,
            routing,
            routing_seed,
            expert_popularity_file,
        } = &parsed
        else {
            panic!("expected qwen36_local")
        };
        // Routing is optional on the wire and defaults to balanced, so an
        // existing preset keeps its meaning.
        assert_eq!(*routing, RoutingKind::Uniform);
        assert!(routing_seed.is_none() && expert_popularity_file.is_none());
        assert_eq!(model.model_config, "model/config/qwen3_6_35b_a3b_fp8.json");
        assert_eq!(model.num_layers, Some(40));
        assert_eq!(model.sim_num_layers, Some(4));
        assert!(model.fp8);
        assert!(std::ptr::eq(parsed.model(), model));

        let (tag, params) = IterArchSel::SCHEMA
            .iter()
            .find(|(tag, _)| *tag == "qwen36_local")
            .expect("qwen36_local provider schema row");
        assert_eq!(*tag, "qwen36_local");
        // Flattened ModelSpec fields are intentionally published once through
        // schema::dump::arch_common, not duplicated on every provider row. TP1
        // and EP1 are architectural invariants, so routing is the ONLY thing
        // this arch adds: it is a property of the workload's token stream, not
        // of a sharding choice, and the grouped GEMM costs it either way.
        let published = serde_json::to_value(params).unwrap();
        let published: Vec<&str> = published
            .as_array()
            .unwrap()
            .iter()
            .map(|param| param["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            published,
            ["routing", "routing_seed", "expert_popularity_file"]
        );
        let popularity = serde_json::to_value(params).unwrap();
        let popularity = popularity
            .as_array()
            .unwrap()
            .iter()
            .find(|param| param["name"] == "expert_popularity_file")
            .expect("expert popularity schema parameter")
            .clone();
        assert_eq!(popularity["affects_cache"], true);
        let common = serde_json::to_value(ModelSpec::PARAMS).unwrap();
        let names = common
            .as_array()
            .unwrap()
            .iter()
            .map(|param| param["name"].as_str().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(
            names,
            ["model_config", "num_layers", "sim_num_layers", "fp8"]
        );
    }

    fn parse_qwen(extra: &str) -> Result<IterArchSel, serde_json::Error> {
        serde_json::from_str(&format!(
            r#"{{"type":"qwen3_moe_dp_attn_ep_ffn","model_config":"model/config/qwen3_235b.json","fp8":false{extra}}}"#
        ))
    }

    fn parse_fp8_qwen(extra: &str) -> Result<IterArchSel, serde_json::Error> {
        serde_json::from_str(&format!(
            r#"{{"type":"qwen3_moe_fp8_dp_attn_ep_ffn","model_config":"model/config/qwen3_235b.json","fp8":true{extra}}}"#
        ))
    }

    fn parse_vllm_qwen(extra: &str) -> Result<IterArchSel, serde_json::Error> {
        serde_json::from_str(&format!(
            r#"{{"type":"qwen3_vllm_moe_dp_attn_ep_ffn","model_config":"model/config/qwen3_235b.json","fp8":true{extra}}}"#
        ))
    }

    fn parse_glm52(extra: &str) -> Result<IterArchSel, serde_json::Error> {
        serde_json::from_str(&format!(
            r#"{{"type":"glm52_vllm_dsa_moe","model_config":"model/config/glm52.json","fp8":false{extra}}}"#
        ))
    }

    #[test]
    fn qwen_selector_parses_profile_path_and_marks_it_cache_relevant() {
        let parsed = parse_qwen(
            r#","attn_tp_size":4,"ep_size":4,"hp_size":1,"nvl_num_gpu":4,"routing":"popularity","expert_popularity_file":"profile_expert_popularity/expert_popularity.json""#,
        )
        .expect("qwen selector with popularity profile parses");
        let IterArchSel::Qwen3MoeDpAttnEpFfn {
            attn_tp_size,
            ep_size,
            expert_popularity_file,
            ..
        } = parsed
        else {
            panic!("expected qwen3_moe_dp_attn_ep_ffn")
        };
        assert_eq!(attn_tp_size, 4);
        assert_eq!(ep_size, 4);
        assert_eq!(
            expert_popularity_file.as_deref(),
            Some("profile_expert_popularity/expert_popularity.json")
        );

        let (_, params) = IterArchSel::SCHEMA
            .iter()
            .find(|(tag, _)| *tag == "qwen3_moe_dp_attn_ep_ffn")
            .expect("qwen selector schema row");
        let params = serde_json::to_value(params).unwrap();
        let popularity = params
            .as_array()
            .unwrap()
            .iter()
            .find(|param| param["name"] == "expert_popularity_file")
            .expect("expert popularity schema parameter");
        assert_eq!(popularity["affects_cache"], true);
    }

    #[test]
    fn vllm_qwen_selector_is_a_distinct_public_arch_with_the_same_parallel_contract() {
        assert!(matches!(
            parse_fp8_qwen(r#", "attn_tp_size":4,"ep_size":8,"hp_size":1,"nvl_num_gpu":8"#,)
                .unwrap(),
            IterArchSel::Qwen3MoeFp8DpAttnEpFfn { .. }
        ));
        let parsed = parse_vllm_qwen(
            r#", "attn_tp_size":4,"ep_size":4,"hp_size":1,"nvl_num_gpu":4,"routing":"popularity","expert_popularity_file":"expert_popularity.json""#,
        )
        .expect("vLLM-alignment Qwen selector parses");
        assert!(matches!(
            parsed,
            IterArchSel::Qwen3VllmMoeDpAttnEpFfn {
                attn_tp_size: 4,
                ep_size: 4,
                hp_size: 1,
                nvl_num_gpu: 4,
                expert_popularity_file: Some(ref path),
                ..
            } if path == "expert_popularity.json"
        ));

        let tags = IterArchSel::SCHEMA
            .iter()
            .map(|(tag, _)| *tag)
            .collect::<Vec<_>>();
        assert!(tags.contains(&"qwen3_moe_dp_attn_ep_ffn"));
        assert!(tags.contains(&"qwen3_moe_fp8_dp_attn_ep_ffn"));
        assert!(tags.contains(&"qwen3_vllm_moe_dp_attn_ep_ffn"));
    }

    #[test]
    fn glm52_vllm_selector_is_registered_and_shares_the_glm_parameter_surface() {
        // `fp8: true` pairs with the FP8 checkpoint's config, not the BF16 one:
        // `model/work/floors.py` rejects the mismatched combination, and this
        // literal is what gets copied into new presets.
        let parsed: IterArchSel = serde_json::from_str(
            r#"{"type":"glm52_vllm_dsa_moe","model_config":"model/config/glm52_fp8.json","fp8":true}"#,
        )
        .expect("vLLM-granularity GLM selector parses");
        let IterArchSel::Glm52VllmDsaMoe {
            model,
            ep_size,
            nvl_num_gpu,
            routing,
            routing_seed,
            mtp_mode,
            expert_popularity_file,
        } = &parsed
        else {
            panic!("expected glm52_vllm_dsa_moe")
        };
        assert_eq!(model.model_config, "model/config/glm52_fp8.json");
        assert!(model.fp8);
        assert_eq!(*ep_size, 8);
        assert_eq!(*nvl_num_gpu, 8);
        assert_eq!(*routing, RoutingKind::Uniform);
        assert_eq!(*routing_seed, None);
        assert_eq!(*mtp_mode, Glm52MtpMode::Off);
        assert_eq!(*expert_popularity_file, None);
        assert_eq!(parsed.model().model_config, model.model_config);

        let tags = IterArchSel::SCHEMA
            .iter()
            .map(|(tag, _)| *tag)
            .collect::<Vec<_>>();
        assert!(tags.contains(&"glm52_vllm_dsa_moe"));
    }

    #[test]
    fn glm52_nvfp4_selector_defaults_to_tp4_ep4() {
        let parsed: IterArchSel = serde_json::from_str(
            r#"{"type":"glm52_vllm_nvfp4_dsa_moe","model_config":"model/config/glm52_nvfp4.json","fp8":false}"#,
        )
        .expect("B200 NVFP4 GLM selector parses");
        let IterArchSel::Glm52VllmNvfp4DsaMoe {
            model,
            ep_size,
            nvl_num_gpu,
            max_model_len,
            routing,
            routing_seed,
            mtp_mode,
            expert_popularity_file,
            token_corpus_file,
        } = &parsed
        else {
            panic!("expected glm52_vllm_nvfp4_dsa_moe")
        };
        assert_eq!(model.model_config, "model/config/glm52_nvfp4.json");
        assert!(!model.fp8);
        assert_eq!((*ep_size, *nvl_num_gpu), (4, 4));
        assert_eq!(*max_model_len, 1_048_576);
        assert_eq!(*routing, RoutingKind::Uniform);
        assert_eq!(*routing_seed, None);
        assert_eq!(*mtp_mode, Glm52MtpMode::Off);
        assert_eq!(*expert_popularity_file, None);
        assert_eq!(*token_corpus_file, None);
        assert!(std::ptr::eq(parsed.model(), model));
        assert!(IterArchSel::SCHEMA
            .iter()
            .any(|(tag, _)| *tag == "glm52_vllm_nvfp4_dsa_moe"));
    }

    #[test]
    fn glm52_sglang_nvfp4_selector_requires_explicit_tp_and_context_without_ep_knobs() {
        let parsed: IterArchSel = serde_json::from_str(
            r#"{"type":"glm52_sglang_nvfp4_tp_dsa_moe","model_config":"model/config/glm52_nvfp4.json","fp8":false,"tp_size":4,"max_model_len":8192}"#,
        )
        .expect("SGLang NVFP4 pure-TP selector parses");
        let IterArchSel::Glm52SglangNvfp4TpDsaMoe {
            model,
            tp_size,
            max_model_len,
            routing,
            routing_seed,
            mtp_mode,
            expert_popularity_file,
            token_corpus_file,
        } = &parsed
        else {
            panic!("expected glm52_sglang_nvfp4_tp_dsa_moe")
        };
        assert_eq!(model.model_config, "model/config/glm52_nvfp4.json");
        assert!(!model.fp8);
        assert_eq!(*tp_size, 4);
        assert_eq!(*max_model_len, 8_192);
        assert_eq!(*routing, RoutingKind::Uniform);
        assert_eq!(*routing_seed, None);
        assert_eq!(*mtp_mode, Glm52MtpMode::Off);
        assert_eq!(*expert_popularity_file, None);
        assert_eq!(*token_corpus_file, None);
        assert!(std::ptr::eq(parsed.model(), model));

        let params = IterArchSel::SCHEMA
            .iter()
            .find(|(tag, _)| *tag == "glm52_sglang_nvfp4_tp_dsa_moe")
            .expect("SGLang pure-TP tag is published")
            .1;
        let names = params.iter().map(|param| param.name).collect::<Vec<_>>();
        assert!(names.contains(&"tp_size"));
        assert!(!names.contains(&"ep_size"));
        assert!(!names.contains(&"nvl_num_gpu"));

        for incomplete in [
            r#"{"type":"glm52_sglang_nvfp4_tp_dsa_moe","model_config":"model/config/glm52_nvfp4.json","fp8":false,"max_model_len":8192}"#,
            r#"{"type":"glm52_sglang_nvfp4_tp_dsa_moe","model_config":"model/config/glm52_nvfp4.json","fp8":false,"tp_size":4}"#,
        ] {
            assert!(serde_json::from_str::<IterArchSel>(incomplete).is_err());
        }
    }

    #[test]
    fn glm52_selector_accepts_a_measured_expert_popularity_profile() {
        let parsed: IterArchSel = serde_json::from_str(
            r#"{"type":"glm52_vllm_dsa_moe","model_config":"model/config/glm52_fp8.json","fp8":true,
                 "routing":"popularity","expert_popularity_file":"profile_expert_popularity/expert_popularity.json"}"#,
        )
        .expect("GLM selector accepts an expert-popularity profile");
        let IterArchSel::Glm52VllmDsaMoe {
            expert_popularity_file,
            ..
        } = parsed
        else {
            panic!("expected glm52_vllm_dsa_moe")
        };
        assert_eq!(
            expert_popularity_file.as_deref(),
            Some("profile_expert_popularity/expert_popularity.json")
        );
    }

    #[test]
    fn glm52_selector_defaults_and_model_are_exact() {
        let parsed = parse_glm52("").expect("default GLM selector parses");
        let IterArchSel::Glm52VllmDsaMoe {
            model,
            ep_size,
            nvl_num_gpu,
            routing,
            routing_seed,
            mtp_mode,
            expert_popularity_file,
        } = &parsed
        else {
            panic!("expected glm52_vllm_dsa_moe")
        };
        assert_eq!(model.model_config, "model/config/glm52.json");
        assert!(!model.fp8);
        assert_eq!(*ep_size, 8);
        assert_eq!(*nvl_num_gpu, 8);
        assert_eq!(*routing, RoutingKind::Uniform);
        assert_eq!(*routing_seed, None);
        assert_eq!(*mtp_mode, Glm52MtpMode::Off);
        assert_eq!(*expert_popularity_file, None);
        assert!(std::ptr::eq(parsed.model(), model));
    }

    #[test]
    fn glm52_selector_parses_parallel_routing_and_every_mtp_mode() {
        for (wire, expected) in [
            ("off", Glm52MtpMode::Off),
            ("full_index", Glm52MtpMode::FullIndex),
            ("index_share", Glm52MtpMode::IndexShare),
        ] {
            let parsed = parse_glm52(&format!(
                r#","ep_size":16,"nvl_num_gpu":8,"routing":"random","routing_seed":73,"mtp_mode":"{wire}""#
            ))
            .unwrap();
            assert!(matches!(
                parsed,
                IterArchSel::Glm52VllmDsaMoe {
                    ep_size: 16,
                    nvl_num_gpu: 8,
                    routing: RoutingKind::Random,
                    routing_seed: Some(73),
                    mtp_mode,
                    ..
                } if mtp_mode == expected
            ));
        }
    }

    #[test]
    fn glm52_selector_rejects_malformed_mtp_mode() {
        let error = parse_glm52(r#","mtp_mode":"shared""#).unwrap_err();
        assert!(error.to_string().contains("unknown variant"));
    }

    #[test]
    fn glm52_schema_exposes_exact_defaults_choices_and_cache_keys() {
        let (_, params) = IterArchSel::SCHEMA
            .iter()
            .find(|(tag, _)| *tag == "glm52_vllm_dsa_moe")
            .expect("glm52 selector schema row");
        let params = serde_json::to_value(params).unwrap();
        let get = |name: &str| {
            params
                .as_array()
                .unwrap()
                .iter()
                .find(|param| param["name"] == name)
                .unwrap()
        };
        for name in ["ep_size", "nvl_num_gpu"] {
            let param = get(name);
            assert_eq!(param["default"], 8);
            assert_eq!(param["affects_cache"], true);
        }
        let routing = get("routing");
        assert_eq!(routing["default"], "uniform");
        assert_eq!(
            routing["choices"],
            serde_json::json!(["uniform", "random", "popularity"])
        );
        let mtp = get("mtp_mode");
        assert_eq!(mtp["default"], "off");
        assert_eq!(
            mtp["choices"],
            serde_json::json!(["off", "full_index", "index_share"])
        );
        assert_eq!(mtp["affects_cache"], true);
    }

    #[test]
    fn retired_glm52_selector_is_not_published_or_accepted() {
        assert!(!IterArchSel::SCHEMA
            .iter()
            .any(|(tag, _)| *tag == "glm52_dsa_moe"));
        let raw =
            r#"{"type":"glm52_dsa_moe","model_config":"model/config/glm52.json","fp8":false}"#;
        assert!(serde_json::from_str::<IterArchSel>(raw).is_err());
    }

    fn checked_in(config: &str) -> String {
        format!("{}/model/config/{config}.json", env!("CARGO_MANIFEST_DIR"))
    }

    /// An arch's own `max_model_len` wins; without one, the checkpoint's
    /// `max_position_embeddings`, read from `text_config` for Qwen3.6.
    #[test]
    fn max_model_len_is_the_arch_param_else_the_checkpoints_positions() {
        let limit = |arch: &str, config: &str, extra: &str| {
            let raw = format!(
                r#"{{"type":"{arch}","model_config":"{}","fp8":false{extra}}}"#,
                checked_in(config)
            );
            serde_json::from_str::<IterArchSel>(&raw)
                .unwrap()
                .max_model_len()
                .unwrap()
        };
        assert_eq!(
            limit("llama3_dense_tp", "llama3_8b", r#","tp_size":2"#),
            131_072
        );
        assert_eq!(limit("qwen36_local", "qwen3_6_35b_a3b_fp8", ""), 262_144);
        assert_eq!(
            limit("glm52_vllm_nvfp4_dsa_moe", "glm52_nvfp4", ""),
            1_048_576
        );
        assert_eq!(
            limit(
                "glm52_vllm_nvfp4_dsa_moe",
                "glm52_nvfp4",
                r#","max_model_len":8192"#
            ),
            8192
        );
        assert_eq!(
            limit("glm53_flash_vllm_fp8_kda_dsa_moe", "glm53_flash", ""),
            8192
        );
        // DeepSeek-V4.1 defaults to the checkpoint's 1M positions; the
        // capture presets pin their 131072.
        for arch in [
            "deepseek_v41_vllm",
            "deepseek_v41_vllm_serial_streams",
            "deepseek_v41_vllm_dp_attn_ep_moe",
        ] {
            assert_eq!(limit(arch, "deepseek_v41_flash", ""), 1_048_576);
            assert_eq!(
                limit(arch, "deepseek_v41_flash", r#","max_model_len":131072"#),
                131_072
            );
        }

        let attn = format!(
            r#"{{"type":"qwen3_attn_tp","model_config":"{}","fp8":false,"attn_tp_size":4}}"#,
            checked_in("qwen3_235b")
        );
        let attn: AttnArchSel = serde_json::from_str(&attn).unwrap();
        assert_eq!(attn.max_model_len().unwrap(), 40_960);
    }

    /// DeepSeek-V4.1 takes no `max_model_len` past the trained positions.
    #[test]
    fn deepseek_v41_refuses_a_max_model_len_past_its_positions() {
        let raw = format!(
            r#"{{"type":"deepseek_v41_vllm","model_config":"{}","fp8":true,"max_model_len":1048577}}"#,
            checked_in("deepseek_v41_flash")
        );
        let error = serde_json::from_str::<IterArchSel>(&raw)
            .unwrap()
            .max_model_len()
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("max_model_len must be 1..=1048576"),
            "{error}"
        );
    }

    #[test]
    fn a_checkpoint_without_positions_needs_an_explicit_max_model_len() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.json");
        std::fs::write(&path, r#"{"hidden_size": 8}"#).unwrap();
        let raw = format!(
            r#"{{"type":"llama3_dense","model_config":"{}","fp8":false}}"#,
            path.display()
        );
        let error = serde_json::from_str::<IterArchSel>(&raw)
            .unwrap()
            .max_model_len()
            .unwrap_err()
            .to_string();
        assert!(error.contains("has no max_position_embeddings"), "{error}");
    }
}
// ── layer-wise attn / ffn contract (AFD) ────────────────────────────────────

#[derive(Debug, Clone, Deserialize, ProviderSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AttnArchSel {
    /// Qwen3-MoE attention side (layer-wise AFD attn pool). **One worker = one DP
    /// shard**: attention sharded over `attn_tp_size` head-parallel ranks, with its
    /// own KV cache and request stream. Data parallelism is the attn pool's
    /// `replicas` (= the unified arch's `ep_size / attn_tp_size`), not an arch
    /// param. Pairs with the `qwen3_ffn_moe` ffn arch.
    Qwen3AttnTp {
        #[serde(flatten)]
        model: ModelSpec,
        /// Attention tensor-parallelism size (heads sharded across these ranks).
        #[param(default = 4, cache_key)]
        attn_tp_size: u16,
    },
}

impl AttnArchSel {
    /// The model identity/dims this arch operates on (every variant carries it).
    pub fn model(&self) -> &ModelSpec {
        match self {
            Self::Qwen3AttnTp { model, .. } => model,
        }
    }

    /// The longest request this attention side serves; see
    /// [`IterArchSel::max_model_len`]. The FFN side holds no context.
    pub fn max_model_len(&self) -> anyhow::Result<u32> {
        match self {
            Self::Qwen3AttnTp { model, .. } => model.max_position_embeddings(),
        }
    }
}

#[derive(Debug, Clone, Deserialize, ProviderSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum FfnArchSel {
    /// BF16/native Qwen3-MoE FFN side (layer-wise AFD ffn pool): qkv / o_proj (on the attn-TP
    /// layout) + post_norm + router + EP MoE, plus the iteration embed / final_norm
    /// / lm_head. Mirrors the FFN-side cost of the unified `qwen3_moe_dp_attn_ep_ffn`;
    /// pairs with a `qwen3_attn` model whose `fp8` field is false.
    Qwen3FfnMoe {
        #[serde(flatten)]
        model: ModelSpec,
        /// Attention tensor-parallelism size. Drives the qkv / o_proj per-rank
        /// shape AND the MoE combine residing-group width (a token resides on its
        /// qkv/o_proj TP group, so combine fans the reduced output back to all
        /// `attn_tp_size` ranks). Must match the paired attn arch's `attn_tp_size`.
        #[param(default = 4, cache_key)]
        attn_tp_size: u16,
        /// Expert-parallelism size (FFN expert ranks; spans the whole replica).
        /// `num_dp_groups = ep_size / attn_tp_size`.
        #[param(default = 8, cache_key)]
        ep_size: u16,
        /// NVLink-domain size — partitions `ep_size` ranks into NVL domains for the
        /// intra/inter split of MoE dispatch/combine.
        #[param(default = 8, cache_key)]
        nvl_num_gpu: u16,
        /// Expert routing distribution: `uniform` (default) or `random` (seeded by
        /// `routing_seed`). Drives the L2 MoE dispatch/combine simulation.
        #[serde(default)]
        #[param(string, default = "uniform", choices = SYNTHETIC_ROUTING_KINDS, cache_key)]
        routing: RoutingKind,
        /// Seed for `routing = random` (ignored for `uniform`).
        #[serde(default)]
        #[param(cache_key)]
        routing_seed: Option<u64>,
    },
    /// Native FP8 Qwen3-MoE FFN side. This is a separate provider because its
    /// pre/post projection and lm-head slots are quant+GEMM compound ops. It
    /// pairs with a `qwen3_attn` model whose `fp8` field is true.
    Qwen3Fp8FfnMoe {
        #[serde(flatten)]
        model: ModelSpec,
        #[param(default = 4, cache_key)]
        attn_tp_size: u16,
        #[param(default = 8, cache_key)]
        ep_size: u16,
        #[param(default = 8, cache_key)]
        nvl_num_gpu: u16,
        #[serde(default)]
        #[param(string, default = "uniform", choices = SYNTHETIC_ROUTING_KINDS, cache_key)]
        routing: RoutingKind,
        #[serde(default)]
        #[param(cache_key)]
        routing_seed: Option<u64>,
    },
}

impl FfnArchSel {
    /// The model identity/dims this arch operates on (every variant carries it).
    pub fn model(&self) -> &ModelSpec {
        match self {
            Self::Qwen3FfnMoe { model, .. } | Self::Qwen3Fp8FfnMoe { model, .. } => model,
        }
    }
}

#[cfg(test)]
mod layerwise_tests {
    use super::*;

    #[test]
    fn unimplemented_layerwise_placeholders_are_not_published_or_accepted() {
        assert!(!AttnArchSel::SCHEMA
            .iter()
            .any(|(tag, _)| *tag == "llama3_attn_tp"));
        assert!(!FfnArchSel::SCHEMA
            .iter()
            .any(|(tag, _)| *tag == "deepseek_ffn_moe"));

        let llama = r#"{"type":"llama3_attn_tp","model_config":"m.json","fp8":false,"tp_size":2,"head_parallel":1}"#;
        let deepseek = r#"{"type":"deepseek_ffn_moe","model_config":"m.json","fp8":false,"tp_size":2,"ep_size":8}"#;
        assert!(serde_json::from_str::<AttnArchSel>(llama).is_err());
        assert!(serde_json::from_str::<FfnArchSel>(deepseek).is_err());
    }
}
