//! Amazon Ergo (`Amazon-FMR/Ergo`, 1.1T total / 55B active) on AWS Trainium2
//! logical cores (LNC2), as the ergo-trn2 engine is planned to serve it: FP8
//! (E4M3, block-scaled) routed experts, everything else BF16, BF16 KV. One
//! process per logical core, one compiled region per layer (or block), the
//! collectives traced into the regions. Same engine skeleton and host model as
//! the glm5-trn2 engine (`glm53_flash_neuron_fp8.rs`), whose fitted constants
//! are the defaults here.
//!
//! ```text
//! model     64 layers, hidden 8192, GQA 64 q / 8 kv heads x 128; layer l is
//!           global attention when (l + 1) % 4 == 0 (16 layers), else
//!           sliding-window 512 (48 layers); layer 0 dense FFN (32768, relu2),
//!           layers 1-63 MoE: 256 experts top-8 (sigmoid), expert FFN 4096
//!           (up / down, relu2, no gate) + per-expert output RMSNorm, one shared
//!           expert 8192; vocab 262144 (untied); no MTP
//! replica   world ranks; attention DP = world / attn_tp groups of attn_tp
//!           contiguous ranks (heads over TP, KV heads repeated past 8)
//! global    context parallel over `global_cp` DP groups: every request's
//!           global-layer KV is striped over the cp groups; a global layer
//!           all-gathers the cp groups' query rows (per TP rank, over the cp
//!           ranks that hold the same heads), runs attention over its stripe,
//!           and reduce-scatters the partial outputs (+ LSE) back
//! layer     all_gather(tp) -> gqa_proj (norm, wqkv, q/k norm, rope, o_proj
//!           partial) + gqa core (decode | prefill) [+ CP collectives]
//!           -> reduce_scatter(tp); FFN by `moe_dispatch`:
//!           all_gather   all_gather(world) -> moe_partial (router, local experts,
//!                        1/world shared shard) | dense 1/world -> reduce_scatter(world)
//!           all_to_all   all_gather(tp) -> shared expert | dense, TP over the group
//!                        -> reduce_scatter(tp); a2a dispatch -> moe_partial
//!                        (local experts on routed rows) -> a2a combine
//! epilogue  head region: all_gather(tp), lm_head over the sampled rows; combine
//! launch    one leaf per forward: host dispatch beyond its leaves (GLM fit)
//! ```
//!
//! Rows: `gqa_proj` / `gqa_decode` / `gqa_prefill` (new Neuron kinds) and the
//! GLM kinds `moe_partial`, `dense_ffn_partial`, `lm_head`, `embed` at Ergo's
//! shapes; collectives `all_gather` / `reduce_scatter` (`neuron_cc`). Until
//! measured, every compute row is an estimate (backend `neuron_est`,
//! `tools/neuron-bench-import/ergo_rows.py`), see
//! `doc/pr/trn2-ergo/README.md`. An all-to-all is priced as an all-gather of
//! the same per-rank bytes over the world times `a2a_factor` (estimate).
//!
//! Not modeled: host scheduling beyond the fitted constants, first-use stalls,
//! sampling (greedy), host-tier KV reload time (the worker's host tier counts
//! the reloaded tokens; the report prices them offline).

use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;

use crate::arch::contract::{
    IterwiseUnifiedModel, SpeculativeArchInput, SpeculativeUnifiedModel, UnifiedArchInput,
};
use crate::arch::glm53_flash_neuron_fp8::{KindTimeScale, RegionGranularity};
use crate::arch::kv_layout::{gqa_placement, EngineOverhead, KvCacheLayout, KvCachePart};
use crate::common::Fabric;
use crate::timing::bridge::intern_backend;
use crate::timing::bridge::DType;
use crate::timing::kernels::engine::{Kernel, KernelSpec};
use crate::timing::kernels::*;
use crate::timing::slot_input::NeuronLaunchLog;
use crate::timing::{
    BuildError, CostManifest, CostNode, CostTree, CostTreeBuilder, FlatCostNode, LeafMetrics,
    PerfApiBridge, Probe, SlotInput,
};

const BF16: u64 = 2;
const FP32: u64 = 4;
/// Logical cores per Trainium2 chip at LNC2.
pub const CORES_PER_CHIP: u32 = 4;

// ── model ────────────────────────────────────────────────────────────────────

/// The Ergo checkpoint geometry (`config.json` of `Amazon-FMR/Ergo`).
#[derive(Clone, Debug, PartialEq)]
pub struct ErgoModelCfg {
    pub hidden: u32,
    pub num_layers: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub window: u32,
    pub global_every: u32,
    pub dense_blocks: u32,
    pub dense_intermediate: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub moe_intermediate: u32,
    pub shared_intermediate: u32,
    pub vocab_size: u32,
}

#[derive(Deserialize)]
struct ErgoJson {
    hidden_size: u32,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    local_attention_window: u32,
    global_attention_every_n_layers: u32,
    num_dense_blocks: u32,
    first_dense_intermediate_size: u32,
    num_experts: u32,
    num_experts_per_tok: u32,
    moe_intermediate_size: u32,
    shared_intermediate_size: u32,
    vocab_size: u32,
}

impl ErgoModelCfg {
    pub fn from_json(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading {}", path.display()))?;
        let j: ErgoJson = serde_json::from_str(&text)
            .with_context(|| format!("parsing the Ergo config {}", path.display()))?;
        Ok(Self {
            hidden: j.hidden_size,
            num_layers: j.num_hidden_layers,
            num_heads: j.num_attention_heads,
            num_kv_heads: j.num_key_value_heads,
            head_dim: j.head_dim,
            window: j.local_attention_window,
            global_every: j.global_attention_every_n_layers,
            dense_blocks: j.num_dense_blocks,
            dense_intermediate: j.first_dense_intermediate_size,
            num_experts: j.num_experts,
            top_k: j.num_experts_per_tok,
            moe_intermediate: j.moe_intermediate_size,
            shared_intermediate: j.shared_intermediate_size,
            vocab_size: j.vocab_size,
        })
    }

    /// HF `layer_types`: full attention when `(l + 1) % every == 0`.
    pub fn is_global(&self, l: u32) -> bool {
        (l + 1) % self.global_every == 0
    }

    pub fn global_layers(&self) -> u32 {
        (0..self.num_layers).filter(|&l| self.is_global(l)).count() as u32
    }

    pub fn moe_layers(&self) -> u32 {
        self.num_layers - self.dense_blocks
    }
}

// ── knobs ────────────────────────────────────────────────────────────────────

/// How the FFN reaches the experts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MoeDispatch {
    /// The glm5-trn2 engine's: all-gather every row over the world, each rank
    /// runs its experts (and a 1/world shared shard), reduce-scatter back.
    #[default]
    AllGather,
    /// All-to-all dispatch of the routes to the expert ranks and back; the
    /// shared expert and the dense layer run TP over the attention group.
    AllToAll,
}

impl MoeDispatch {
    pub const CHOICES: [&'static str; 2] = ["all_gather", "all_to_all"];
}

/// Per-op implementation keys (`neuron_<impl>` backends). Several keys = the
/// best row per shape.
#[derive(Clone, Debug, PartialEq)]
pub struct ErgoNeuronImpls {
    pub proj: Vec<String>,
    pub decode: Vec<String>,
    pub prefill: Vec<String>,
    pub moe: Vec<String>,
    pub dense: Vec<String>,
    pub lm_head: Vec<String>,
    pub embed: Vec<String>,
}

impl Default for ErgoNeuronImpls {
    fn default() -> Self {
        let v = || vec!["est".to_string()];
        Self {
            proj: v(),
            decode: v(),
            prefill: v(),
            moe: v(),
            dense: v(),
            lm_head: v(),
            embed: v(),
        }
    }
}

/// The layout and engine knobs of one replica.
#[derive(Clone, Debug)]
pub struct ErgoNeuronParallel {
    pub gpu_name: String,
    pub max_model_len: u32,
    pub world: u32,
    pub attn_tp: u32,
    /// DP groups a global layer's KV is striped over (1 = no CP).
    pub global_cp: u32,
    pub moe_dispatch: MoeDispatch,
    /// Expert TP: each expert's intermediate dim split over `moe_tp` ranks
    /// (EP = world / moe_tp); the per-route fp32 partials are all-reduced over
    /// the moe_tp group before the expert RMSNorm.
    pub moe_tp: u32,
    /// All-gather dispatch: the routed outputs go back to the token's owning DP
    /// group by an all-to-all of per-route bf16 rows (the shared-expert partial
    /// still reduce-scatters); false = one reduce-scatter of all partials.
    pub moe_combine_a2a: bool,
    /// Bytes per global-layer KV element: 2 (BF16, approved) or 1 (FP8 what-if:
    /// half the KV capacity cost and half the decode attention read).
    pub global_kv_bytes: u64,
    /// TP group one core per chip (stride 4) with CP on chip pairs (the only
    /// TP8 x CP8 map that loads, j85); false = TP on consecutive cores.
    pub tp_strided: bool,
    /// Decode collectives priced by the fused-in-region model (ergo-trn2
    /// j111/j129/j133: per layer `a`, plus `b` per collective-bearing region)
    /// instead of per-collective rows.
    pub fused_coll: bool,
    /// Global decode attention by the j178 fold model (rows x 16k-bucketed keys)
    /// instead of the gqa_decode rows; `skip_padded_rows` = only real rows run;
    /// `per_row_folds` = each row reads its own folds (else the longest's).
    pub decode_fold_model: bool,
    pub skip_padded_rows: bool,
    pub per_row_folds: bool,
    /// Prefill regions: layers per compiled region (0 = as `region_granularity`)
    /// and the per-region launch / sync cost in series with the device.
    pub prefill_block_layers: u32,
    pub prefill_region_ms: f32,
    /// Prefill regions per layer at prefill_block_layers = 1 (j186: 194 per step).
    pub prefill_regions_per_layer: f32,
    /// Decode calibration on the engine (j226-j256): NKI decode MoE ms per layer,
    /// embed region ms per decode step, unattributed device ms per decode step,
    /// host ms per step outside the device, scale on the fused-collective `b`.
    pub decode_moe_ms: f32,
    pub decode_embed_ms: f32,
    pub decode_step_extra_ms: f32,
    pub host_step_ms: f32,
    pub coll_b_scale: f32,
    /// Scale on the fused-collective per-layer `a` (all kinds), and on the MoE
    /// `a` alone (0 when the MoE row already includes its collectives).
    pub coll_a_scale: f32,
    pub coll_moe_a_scale: f32,
    /// Decode MoE slope per gathered row (ms), and the per-layer region overhead
    /// of per-layer decode regions (ms; 0 = the fused-collective `b` model).
    pub decode_moe_row_ms: f32,
    /// Global decode attention: scale on the fold-model time (0 = KV bytes / 2)
    /// and a fixed extra per global layer per decode step (ms).
    pub kv_attn_scale: f32,
    pub global_layer_extra_ms: f32,
    pub decode_layer_overhead_ms: f32,
    /// Speculative decoding (DSPARK): drafts per verify (0 = off), the verify
    /// step's cost over a 1-token decode step, and the drafter per step (ms).
    pub draft_tokens: u32,
    pub verify_extra_ms: f32,
    pub drafter_ms: f32,
    /// Engine prefill MoE per 1k gathered rows (0 = the moe_partial rows).
    pub prefill_moe_ms_per_k: f32,
    /// Fixed per-1k-token chunk work per global / local prefill layer (j186).
    pub global_prefill_fixed_ms: f32,
    pub local_prefill_fixed_ms: f32,
    /// Global-layer CP prefill attention overhead over the per-stripe rows (j51).
    pub cp_prefill_overhead: f32,
    /// All-to-all time over an all-gather of the same per-rank bytes.
    pub a2a_factor: f32,
    pub region_granularity: RegionGranularity,
    pub block_layers: u32,
    pub spmd_padding: bool,
    pub prefill_buckets: Vec<u32>,
    pub decode_buckets: Vec<u32>,
    /// Compiled context buckets (empty: bucket-free paged kernels, contexts
    /// rounded up to 128).
    pub context_buckets: Vec<u32>,
    pub region_device_factor: f32,
    pub prefill_device_factor: f32,
    pub region_host_ms: f32,
    pub region_gap_ms: f32,
    pub forward_overhead_ms: f32,
    pub step_overhead_ms: f32,
    pub hbm_per_core_gb: f64,
    pub hbm_reserve_gb: f64,
    /// Expert block-scale bytes per FP8 weight byte (1/32: one u8 scale per
    /// 32 weights, the MXFP4 blocks kept; 4/16384: fp32 per 128x128 block).
    pub expert_scale_overhead: f64,
    /// The embedding table lives in host DRAM (rows gathered on the host).
    pub embed_on_host: bool,
    /// attn_tp > 8: the attn_tp / 8 ranks sharing a KV head split its global
    /// KV by context (intra-group CP) instead of replicating it.
    pub kv_split: bool,
    /// Pooled (CP) partitions: cut every prefill chunk into one sequence-
    /// parallel piece per DP group of the partition.
    pub prefill_split: bool,
    /// lm_head (and embedding) vocab-sharded over the whole world (sampled rows
    /// all-gathered over the world) instead of over the TP group.
    pub lm_world: bool,
    pub impls: ErgoNeuronImpls,
    pub kind_time_scale: Vec<KindTimeScale>,
}

impl ErgoNeuronParallel {
    pub fn default_for(gpu_name: &str) -> Self {
        Self {
            gpu_name: gpu_name.to_string(),
            max_model_len: 1_048_576,
            world: 64,
            attn_tp: 8,
            global_cp: 8,
            moe_dispatch: MoeDispatch::AllGather,
            moe_tp: 1,
            moe_combine_a2a: true,
            global_kv_bytes: 2,
            tp_strided: false,
            fused_coll: true,
            decode_fold_model: true,
            skip_padded_rows: false,
            per_row_folds: false,
            prefill_block_layers: 0,
            prefill_region_ms: 0.0,
            prefill_regions_per_layer: 1.0,
            decode_moe_ms: 0.0,
            decode_embed_ms: 0.0,
            decode_step_extra_ms: 0.0,
            host_step_ms: 0.0,
            coll_b_scale: 1.0,
            coll_a_scale: 1.0,
            coll_moe_a_scale: 1.0,
            decode_moe_row_ms: 0.0,
            kv_attn_scale: 0.0,
            global_layer_extra_ms: 0.0,
            decode_layer_overhead_ms: 0.0,
            draft_tokens: 0,
            verify_extra_ms: 0.0,
            drafter_ms: 0.0,
            prefill_moe_ms_per_k: 0.0,
            global_prefill_fixed_ms: 0.0,
            local_prefill_fixed_ms: 0.0,
            cp_prefill_overhead: 1.45,
            a2a_factor: 1.0,
            region_granularity: RegionGranularity::Layer,
            block_layers: 4,
            spmd_padding: true,
            prefill_buckets: vec![2048],
            decode_buckets: vec![8],
            context_buckets: Vec::new(),
            region_device_factor: 1.1052,
            prefill_device_factor: 1.53,
            region_host_ms: 0.9 * 0.28,
            region_gap_ms: 0.05,
            forward_overhead_ms: 2.0 * 0.28,
            step_overhead_ms: 0.12 * 0.28,
            hbm_per_core_gb: 25.769_803_776,
            hbm_reserve_gb: 2.5,
            expert_scale_overhead: 48.0 / 65536.0,
            embed_on_host: false,
            kv_split: true,
            prefill_split: false,
            lm_world: true,
            impls: ErgoNeuronImpls::default(),
            kind_time_scale: Vec::new(),
        }
    }

    pub fn dp(&self) -> u32 {
        self.world / self.attn_tp
    }

    pub fn validate(&self, m: &ErgoModelCfg) -> Result<()> {
        ensure!(
            [1, 2, 4, 8, 16, 32, 64].contains(&self.attn_tp),
            "attn_tp must be a power of two <= 64, got {}",
            self.attn_tp
        );
        ensure!(
            self.world % self.attn_tp == 0,
            "world {} is not a multiple of attn_tp {}",
            self.world,
            self.attn_tp
        );
        ensure!(
            m.num_heads % self.attn_tp == 0,
            "attn_tp {} does not split the {} query heads",
            self.attn_tp,
            m.num_heads
        );
        ensure!(
            self.global_cp >= 1 && self.dp() % self.global_cp == 0,
            "global_cp {} must divide the {} DP groups",
            self.global_cp,
            self.dp()
        );
        ensure!(
            self.moe_tp >= 1 && self.world % self.moe_tp == 0,
            "moe_tp {} must divide the world {}",
            self.moe_tp,
            self.world
        );
        ensure!(
            m.num_experts % (self.world / self.moe_tp) == 0
                && m.moe_intermediate % self.moe_tp == 0,
            "EP {} x expert TP {} does not split {} experts of width {}",
            self.world / self.moe_tp,
            self.moe_tp,
            m.num_experts,
            m.moe_intermediate
        );
        ensure!(self.a2a_factor > 0.0, "a2a_factor must be positive");
        for (name, b) in [
            ("prefill_buckets", &self.prefill_buckets),
            ("decode_buckets", &self.decode_buckets),
        ] {
            ensure!(!b.is_empty(), "{name} is empty");
            ensure!(b.windows(2).all(|w| w[0] < w[1]), "{name} must be ascending");
        }
        ensure!(
            self.context_buckets.windows(2).all(|w| w[0] < w[1]),
            "context_buckets must be ascending"
        );
        // Decode rows need not be sequence-parallel over TP (the engine all-reduces
        // small decode batches); prefill buckets must split over the TP group.
        for &b in self.prefill_buckets.iter() {
            ensure!(
                b % self.attn_tp == 0,
                "bucket {b} is not a multiple of attn_tp {} (sequence-parallel rows)",
                self.attn_tp
            );
        }
        ensure!(self.block_layers >= 1, "block_layers must be positive");
        Ok(())
    }

    /// Contiguous ranks: n < 4 shares one chip; n >= 4 fills chips.
    fn cores_fabric(n: u32) -> Fabric {
        match n.min(CORES_PER_CHIP) {
            0..=1 => Fabric::NeuronC1,
            2 | 3 => Fabric::NeuronC2,
            _ => Fabric::NeuronC4,
        }
    }

    /// Context stripes of a global KV head inside one TP group.
    pub fn kv_split_factor(&self, m: &ErgoModelCfg) -> u32 {
        if self.kv_split && self.attn_tp > m.num_kv_heads {
            self.attn_tp / m.num_kv_heads
        } else {
            1
        }
    }

    /// KV heads one rank of a TP group holds.
    pub fn kv_heads_local(&self, m: &ErgoModelCfg) -> u32 {
        (m.num_kv_heads / self.attn_tp).max(1)
    }
}

/// Fused-in-region decode collective model (j111/j129/j133 fits `a + b / L`,
/// ms): per-layer `a` and per-region `b` for local attention, global attention
/// (CP4 + TP16) and MoE, at decode rows per group `rows` (B 1 -> B 8 linear).
pub fn fused_coll_ab(rows: u32, moe_tp: u32) -> ((f32, f32), (f32, f32), (f32, f32)) {
    let t = ((rows.max(1) as f32 - 1.0) / 7.0).min(1.0);
    let lerp = |x: f32, y: f32| x + (y - x) * t;
    let local = (lerp(0.12, 0.0), lerp(0.25, 1.2));
    let global = (lerp(0.27, 0.31), lerp(3.3, 1.1));
    let moe = if moe_tp > 1 { (0.0, 3.5) } else { (0.28, 1.5) };
    (local, global, moe)
}

/// Log-log interpolation over measured (bytes, ms) points; flat below,
/// linear in bytes above.
fn interp_ms(pts: &[(f64, f64)], bytes: u64) -> f32 {
    let b = (bytes as f64).max(1.0);
    let (x0, y0) = pts[0];
    if b <= x0 {
        return y0 as f32;
    }
    let (xl, yl) = pts[pts.len() - 1];
    if b >= xl {
        return (yl * b / xl) as f32;
    }
    for w in pts.windows(2) {
        let ((x0, y0), (x1, y1)) = (w[0], w[1]);
        if b <= x1 {
            let f = (b.ln() - x0.ln()) / (x1.ln() - x0.ln());
            return (y0.ln() + f * (y1.ln() - y0.ln())).exp() as f32;
        }
    }
    yl as f32
}

/// World-64 all-gather by per-rank shard bytes (ergo-trn2 j86, engine path).
pub fn ag_world_ms(shard: u64) -> f32 {
    interp_ms(
        &[
            (16_384.0, 0.0389),
            (65_536.0, 0.0389),
            (262_144.0, 0.051),
            (1_048_576.0, 0.355),
            (4_194_304.0, 0.833),
        ],
        shard,
    )
}

/// World-64 reduce-scatter by per-rank input bytes (j86).
pub fn rs_world_ms(bytes: u64) -> f32 {
    interp_ms(
        &[
            (1_048_576.0, 0.0767),
            (4_194_304.0, 0.108),
            (16_777_216.0, 0.370),
            (67_108_864.0, 0.529),
            (268_435_456.0, 1.517),
        ],
        bytes,
    )
}

/// World-64 all-to-all device time by per-rank input bytes (ergo-trn2 j85:
/// 37.2 us at 64 KB, 40.4 at 512 KB, 195 at 4 MB, 762 at 16 MB), log-log
/// interpolated, linear in bytes past the ends.
pub fn a2a_world_ms(bytes: u64) -> f32 {
    const PTS: [(f64, f64); 4] = [
        (65_536.0, 0.0372),
        (524_288.0, 0.0404),
        (4_194_304.0, 0.195),
        (16_777_216.0, 0.762),
    ];
    let b = (bytes as f64).max(1.0);
    if b <= PTS[0].0 {
        return PTS[0].1 as f32;
    }
    if b >= PTS[3].0 {
        return (PTS[3].1 * b / PTS[3].0) as f32;
    }
    for w in PTS.windows(2) {
        let ((x0, y0), (x1, y1)) = (w[0], w[1]);
        if b <= x1 {
            let f = (b.ln() - x0.ln()) / (x1.ln() - x0.ln());
            return (y0.ln() + f * (y1.ln() - y0.ln())).exp() as f32;
        }
    }
    PTS[3].1 as f32
}

fn bucket(n: u32, buckets: &[u32]) -> u32 {
    buckets.iter().copied().find(|&b| b >= n).unwrap_or(n)
}

fn bucket_calls(n: u32, buckets: &[u32]) -> Vec<u32> {
    let mut out = Vec::new();
    if n == 0 {
        return out;
    }
    let max = *buckets.last().expect("validated nonempty");
    let mut rest = n;
    while rest > max {
        out.push(max);
        rest -= max;
    }
    out.push(bucket(rest, buckets));
    out
}

// ── probes ───────────────────────────────────────────────────────────────────

trait ShapeProbe<X>: Send + Sync {
    fn kind(&self) -> &'static str;
    fn config(&self) -> serde_json::Value;
    fn eval_at(&self, x: X) -> LeafMetrics;
    fn input_at(&self, x: X) -> SlotInput;
}

struct Shaped<S: KernelSpec, X> {
    kernel: Kernel<S>,
    input: fn(X) -> S::Input,
}

impl<S, X> ShapeProbe<X> for Shaped<S, X>
where
    S: KernelSpec,
    S::Input: Clone + Into<SlotInput>,
    Kernel<S>: Probe<Input = S::Input> + Send + Sync,
    X: Copy + Send + Sync,
{
    fn kind(&self) -> &'static str {
        Probe::kind(&self.kernel)
    }
    fn config(&self) -> serde_json::Value {
        Probe::describe_config(&self.kernel)
    }
    fn eval_at(&self, x: X) -> LeafMetrics {
        Probe::eval(&self.kernel, &(self.input)(x))
    }
    fn input_at(&self, x: X) -> SlotInput {
        (self.input)(x).into()
    }
}

type Rows = Arc<dyn ShapeProbe<u32>>;
type Pair = Arc<dyn ShapeProbe<(u32, u32)>>;
type Comm = Arc<dyn ShapeProbe<u64>>;

fn shaped<S, X>(
    name: &str,
    config: S::Config,
    input: fn(X) -> S::Input,
    bridge: &PerfApiBridge,
) -> Result<Arc<dyn ShapeProbe<X>>, BuildError>
where
    S: KernelSpec,
    S::Input: Clone + Into<SlotInput>,
    Kernel<S>: Probe<Input = S::Input> + Send + Sync,
    X: Copy + Send + Sync + 'static,
{
    Ok(Arc::new(Shaped::<S, X> {
        kernel: Kernel::<S>::build(name.to_string(), config, bridge)?,
        input,
    }))
}

fn backends(impls: &[String]) -> Vec<&'static str> {
    impls
        .iter()
        .map(|i| intern_backend(&format!("neuron_{i}")))
        .collect()
}

struct Kernels {
    embed: Rows,
    proj: Rows,
    local_decode: Pair,
    local_prefill: Pair,
    global_decode: Pair,
    global_prefill: Pair,
    moe: Rows,
    /// Dense layer 0 (1/world shard, or 1/tp under all-to-all).
    dense: Rows,
    /// Shared expert TP over the group (all-to-all only).
    shared: Option<Rows>,
    lm_head: Rows,
    ag_tp: Option<Comm>,
    rs_tp: Option<Comm>,
    ag_cp: Option<Comm>,
    rs_cp: Option<Comm>,
    ag_world: Comm,
    rs_world: Comm,
    ag_etp: Option<Comm>,
    rs_etp: Option<Comm>,
}

impl Kernels {
    fn build(
        name: &str,
        m: &ErgoModelCfg,
        p: &ErgoNeuronParallel,
        bridge: &PerfApiBridge,
    ) -> Result<Self> {
        let gpu = p.gpu_name.clone();
        let n = |leaf: &str| format!("{name}.{leaf}");
        let tp = p.attn_tp;
        let bf16 = DType::Bf16;
        let wfp8 = DType::Fp8E4m3;
        let qh = m.num_heads / tp;
        let kvh = p.kv_heads_local(m);
        let vocab_local = m.vocab_size.div_ceil(if p.lm_world { p.world } else { tp });
        let a2a = p.moe_dispatch == MoeDispatch::AllToAll;
        let proj = shaped::<GqaProjSpec, u32>(
            &n("gqa_proj"),
            GqaProjKernelConfig {
                backends: backends(&p.impls.proj),
                gpu_name: gpu.clone(),
                hidden_size: m.hidden,
                num_q_heads: qh,
                num_kv_heads: kvh,
                head_dim: m.head_dim,
                dtype: bf16,
                weight_dtype: bf16,
            },
            |num_tokens| GqaProjKernelInput { num_tokens },
            bridge,
        )?;
        let dec = |leaf: &str, window: u32| -> Result<Pair> {
            Ok(shaped::<GqaDecodeSpec, (u32, u32)>(
                &n(leaf),
                GqaDecodeKernelConfig {
                    backends: backends(&p.impls.decode),
                    gpu_name: gpu.clone(),
                    num_q_heads: qh,
                    num_kv_heads: kvh,
                    head_dim: m.head_dim,
                    window,
                    dtype: bf16,
                },
                |(batch_size, context_len)| GqaDecodeKernelInput {
                    batch_size,
                    context_len,
                },
                bridge,
            )?)
        };
        let pre = |leaf: &str, window: u32| -> Result<Pair> {
            Ok(shaped::<GqaPrefillSpec, (u32, u32)>(
                &n(leaf),
                GqaPrefillKernelConfig {
                    backends: backends(&p.impls.prefill),
                    gpu_name: gpu.clone(),
                    num_q_heads: qh,
                    num_kv_heads: kvh,
                    head_dim: m.head_dim,
                    window,
                    dtype: bf16,
                },
                |(num_tokens, context_len)| GqaPrefillKernelInput {
                    num_tokens,
                    context_len,
                },
                bridge,
            )?)
        };
        let ep = p.world;
        let moe_ep = p.world / p.moe_tp;
        let moe = shaped::<MoePartialSpec, u32>(
            &n("moe_partial"),
            MoePartialKernelConfig {
                backends: backends(&p.impls.moe),
                gpu_name: gpu.clone(),
                hidden_size: m.hidden,
                num_experts: m.num_experts,
                top_k: m.top_k,
                local_experts: m.num_experts / moe_ep,
                intermediate_size: m.moe_intermediate / p.moe_tp,
                shared_intermediate_size: if a2a {
                    0
                } else {
                    m.shared_intermediate.div_ceil(ep)
                },
                dtype: bf16,
                weight_dtype: wfp8,
            },
            |num_tokens| MoePartialKernelInput { num_tokens },
            bridge,
        )?;
        let dense_cfg = |inter: u32| DenseFfnPartialKernelConfig {
            backends: backends(&p.impls.dense),
            gpu_name: gpu.clone(),
            hidden_size: m.hidden,
            intermediate_size: inter,
            dtype: bf16,
            weight_dtype: bf16,
        };
        let dense = shaped::<DenseFfnPartialSpec, u32>(
            &n("dense_ffn_partial"),
            dense_cfg(m.dense_intermediate.div_ceil(if a2a { tp } else { ep })),
            |num_tokens| DenseFfnPartialKernelInput { num_tokens },
            bridge,
        )?;
        let shared = if a2a {
            Some(shaped::<DenseFfnPartialSpec, u32>(
                &n("shared_expert"),
                dense_cfg(m.shared_intermediate.div_ceil(tp)),
                |num_tokens| DenseFfnPartialKernelInput { num_tokens },
                bridge,
            )?)
        } else {
            None
        };
        let lm_head = shaped::<LmHeadSpec, u32>(
            &n("lm_head"),
            LmHeadKernelConfig {
                backends: backends(&p.impls.lm_head),
                gpu_name: gpu.clone(),
                hidden_size: m.hidden,
                vocab_size: vocab_local,
                hc_mult: 1,
                dtype: bf16,
            },
            |num_tokens| LmHeadKernelInput { num_tokens },
            bridge,
        )?;
        let embed = shaped::<EmbedSpec, u32>(
            &n("embed"),
            EmbedKernelConfig {
                backends: backends(&p.impls.embed),
                gpu_name: gpu.clone(),
                hidden_size: m.hidden,
                vocab_size: vocab_local,
                hc_mult: 1,
                dtype: bf16,
            },
            |num_tokens| EmbedKernelInput { num_tokens },
            bridge,
        )?;
        let cc = vec![intern_backend("neuron_cc")];
        let ag = |label: &str, ranks: u32, fabric: Fabric| -> Result<Comm> {
            Ok(shaped::<AllGatherSpec, u64>(
                &n(label),
                AllGatherKernelConfig {
                    backends: cc.clone(),
                    gpu_name: gpu.clone(),
                    num_gpus: ranks,
                    fabric,
                },
                |message_size_bytes| AllGatherKernelInput { message_size_bytes },
                bridge,
            )?)
        };
        let rs = |label: &str, ranks: u32, fabric: Fabric| -> Result<Comm> {
            Ok(shaped::<ReduceScatterSpec, u64>(
                &n(label),
                ReduceScatterKernelConfig {
                    backends: cc.clone(),
                    gpu_name: gpu.clone(),
                    num_gpus: ranks,
                    fabric,
                },
                |message_size_bytes| ReduceScatterKernelInput { message_size_bytes },
                bridge,
            )?)
        };
        // Rank maps that load (ergo-trn2 INTERFACES "Rank maps for collectives", j85):
        // TP on consecutive cores (CP across chips, stride 16 for TP16 x CP4), or
        // TP one core per chip (stride 4) with CP on a chip pair (TP8 x CP8).
        let tpf = if p.tp_strided {
            Fabric::NeuronC1
        } else {
            ErgoNeuronParallel::cores_fabric(tp)
        };
        let (ag_tp, rs_tp) = if tp > 1 {
            (
                Some(ag("all_gather_tp", tp, tpf)?),
                Some(rs("reduce_scatter_tp", tp, tpf)?),
            )
        } else {
            (None, None)
        };
        // The cp ranks holding the same heads sit in different groups: one
        // core per chip whenever a group spans at least a chip.
        let cpf = if p.tp_strided {
            Fabric::NeuronC4
        } else if tp >= CORES_PER_CHIP {
            Fabric::NeuronC1
        } else {
            ErgoNeuronParallel::cores_fabric(p.global_cp)
        };
        // The KV-split pair inside a consecutive TP group exchanges on-chip; the
        // priced collective spans the cp groups.
        let cpn = if p.global_cp > 1 {
            p.global_cp
        } else {
            p.kv_split_factor(m)
        };
        let (ag_cp, rs_cp) = if cpn > 1 {
            (
                Some(ag("all_gather_cp", cpn, cpf)?),
                Some(rs("reduce_scatter_cp", cpn, cpf)?),
            )
        } else {
            (None, None)
        };
        let wf = ErgoNeuronParallel::cores_fabric(p.world);
        Ok(Self {
            embed,
            proj,
            local_decode: dec("gqa_decode_local", m.window)?,
            local_prefill: pre("gqa_prefill_local", m.window)?,
            global_decode: dec("gqa_decode_global", 0)?,
            global_prefill: pre("gqa_prefill_global", 0)?,
            moe,
            dense,
            shared,
            lm_head,
            ag_tp,
            rs_tp,
            ag_cp,
            rs_cp,
            ag_world: ag("all_gather_world", p.world, wf)?,
            rs_world: rs("reduce_scatter_world", p.world, wf)?,
            ag_etp: if p.moe_tp > 1 {
                Some(ag("all_gather_etp", p.moe_tp, ErgoNeuronParallel::cores_fabric(p.moe_tp))?)
            } else {
                None
            },
            rs_etp: if p.moe_tp > 1 {
                Some(rs("reduce_scatter_etp", p.moe_tp, ErgoNeuronParallel::cores_fabric(p.moe_tp))?)
            } else {
                None
            },
        })
    }
}

// ── the step's shapes ────────────────────────────────────────────────────────

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct GroupShape {
    decode_reqs: u32,
    /// Prefill chunks: (padded rows, context bucket of the chunk's end).
    chunks: Vec<(u32, u32)>,
    /// Mean KV per padded decode row (sum of the real requests' KV over the
    /// padded rows; padding rows read nothing).
    context: u32,
    /// Real (unpadded) decode rows, the longest decode KV, and the mean KV per
    /// real row (the fold-based global decode model).
    real_decode: u32,
    max_kv: u32,
    mean_kv: u32,
}

impl GroupShape {
    fn rows(&self) -> u32 {
        self.decode_reqs + self.chunks.iter().map(|c| c.0).sum::<u32>()
    }
    fn sample_rows(&self) -> u32 {
        self.decode_reqs + self.chunks.len() as u32
    }
}

#[derive(Clone, Debug, Default)]
struct ForwardShape {
    groups: Vec<GroupShape>,
    /// Unpadded rows of the forward (real decode rows / prefill tokens): the
    /// routed-expert cost follows the real routes (padding rows are masked out
    /// of the router).
    real: u32,
}

impl ForwardShape {
    fn runs(&self) -> bool {
        self.groups.iter().any(|g| g.rows() > 0)
    }
    fn gathered(&self) -> u32 {
        self.groups.iter().map(GroupShape::rows).sum()
    }
}

#[derive(Clone, Debug, Default)]
struct GroupStep {
    decode_reqs: u32,
    /// Verify rows per decode request (1 without speculation).
    query_len: u32,
    decode_max_kv: u32,
    /// Sum of the decode requests' KV lengths (paged attention reads each
    /// request's own context, not the longest).
    decode_sum_kv: u64,
    chunks: Vec<(u32, u32)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum View {
    Decode,
    Prefill,
}

// ── leaves ───────────────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mixer {
    Local,
    Global,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ffn {
    Dense,
    Moe,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    Embed,
    EmbedRs,
    AgTp,
    Proj,
    AgCp,
    Core(Mixer),
    RsCp,
    RsTp,
    /// FFN: all-gather mode.
    AgWorld,
    Ffn(Ffn),
    RsWorld,
    /// FFN: all-to-all mode (shared expert / dense over the TP group).
    FfnAgTp,
    GroupFfn(Ffn),
    FfnRsTp,
    A2aDispatch,
    A2aCombine,
    /// Expert-TP all-reduce of the per-route fp32 partials (rs + ag).
    EtpReduce,
    HeadAg,
    LmHead,
    Combine,
    Launch,
    Step,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Region {
    Embed,
    Layer(usize),
    Head,
    Combine,
    None,
}

#[derive(Clone, Debug)]
struct LeafPlan {
    op: Op,
    forward: usize,
    region: Region,
    scales: Vec<(u32, f32)>,
}

#[derive(Clone, Debug)]
struct ForwardPlan {
    view: View,
    layers: Vec<(Mixer, Ffn, u32)>,
}

impl ForwardPlan {
    fn layer_count(&self) -> u32 {
        self.layers.iter().map(|l| l.2).sum()
    }
}

fn layer_groups(m: &ErgoModelCfg) -> Vec<(Mixer, Ffn, u32)> {
    let mut groups: Vec<(Mixer, Ffn, u32)> = Vec::new();
    for l in 0..m.num_layers {
        let mixer = if m.is_global(l) {
            Mixer::Global
        } else {
            Mixer::Local
        };
        let ffn = if l < m.dense_blocks {
            Ffn::Dense
        } else {
            Ffn::Moe
        };
        match groups.iter_mut().find(|g| (g.0, g.1) == (mixer, ffn)) {
            Some(g) => g.2 += 1,
            None => groups.push((mixer, ffn, 1)),
        }
    }
    groups
}

fn op_label(op: Op) -> &'static str {
    match op {
        Op::Embed => "embed",
        Op::EmbedRs => "embed_reduce_scatter_tp",
        Op::AgTp => "all_gather_tp",
        Op::Proj => "gqa_proj",
        Op::AgCp => "all_gather_cp",
        Op::Core(Mixer::Local) => "attn_local",
        Op::Core(Mixer::Global) => "attn_global",
        Op::RsCp => "reduce_scatter_cp",
        Op::RsTp => "reduce_scatter_tp",
        Op::AgWorld => "all_gather_world",
        Op::Ffn(Ffn::Moe) => "moe_partial",
        Op::Ffn(Ffn::Dense) => "dense_ffn_partial",
        Op::RsWorld => "reduce_scatter_world",
        Op::FfnAgTp => "ffn_all_gather_tp",
        Op::GroupFfn(Ffn::Moe) => "shared_expert",
        Op::GroupFfn(Ffn::Dense) => "dense_ffn_partial",
        Op::FfnRsTp => "ffn_reduce_scatter_tp",
        Op::A2aDispatch => "a2a_dispatch",
        Op::A2aCombine => "a2a_combine",
        Op::EtpReduce => "expert_tp_allreduce",
        Op::HeadAg => "head_all_gather_tp",
        Op::LmHead => "lm_head",
        Op::Combine => "combine_all_gather",
        Op::Launch => "launch",
        Op::Step => "step",
    }
}

fn mixer_name(m: Mixer) -> &'static str {
    match m {
        Mixer::Local => "local",
        Mixer::Global => "global",
    }
}

fn ffn_name(f: Ffn) -> &'static str {
    match f {
        Ffn::Dense => "dense",
        Ffn::Moe => "moe",
    }
}

struct PlanBuilder<'a> {
    name: String,
    b: CostTreeBuilder,
    leaves: Vec<LeafPlan>,
    forwards: Vec<ForwardPlan>,
    k: &'a Kernels,
    p: &'a ErgoNeuronParallel,
}

impl PlanBuilder<'_> {
    fn kind_config(&self, op: Op) -> (&'static str, serde_json::Value) {
        let k = self.k;
        let rows = |r: &Rows| (r.kind(), r.config());
        let pair = |r: &Pair| (r.kind(), r.config());
        let comm = |c: &Option<Comm>| match c {
            Some(c) => (c.kind(), c.config()),
            None => ("all_gather", serde_json::json!({"num_gpus": 1})),
        };
        match op {
            Op::Embed => rows(&k.embed),
            Op::EmbedRs | Op::RsTp | Op::FfnRsTp => comm(&k.rs_tp),
            Op::HeadAg if self.p.lm_world => (k.ag_world.kind(), k.ag_world.config()),
            Op::AgTp | Op::HeadAg | Op::FfnAgTp => comm(&k.ag_tp),
            Op::Proj => rows(&k.proj),
            Op::AgCp => comm(&k.ag_cp),
            Op::RsCp => comm(&k.rs_cp),
            Op::Core(mixer) => {
                let decode = self.forwards.last().map(|f| f.view) == Some(View::Decode);
                match (mixer, decode) {
                    (Mixer::Local, true) => pair(&k.local_decode),
                    (Mixer::Local, false) => pair(&k.local_prefill),
                    (Mixer::Global, true) => pair(&k.global_decode),
                    (Mixer::Global, false) => pair(&k.global_prefill),
                }
            }
            Op::AgWorld | Op::Combine | Op::A2aDispatch | Op::A2aCombine => {
                (k.ag_world.kind(), k.ag_world.config())
            }
            Op::Ffn(Ffn::Moe) => rows(&k.moe),
            Op::Ffn(Ffn::Dense) | Op::GroupFfn(Ffn::Dense) => rows(&k.dense),
            Op::GroupFfn(Ffn::Moe) => match &k.shared {
                Some(s) => rows(s),
                None => rows(&k.dense),
            },
            Op::RsWorld => (k.rs_world.kind(), k.rs_world.config()),
            Op::EtpReduce => comm(&k.rs_etp),
            Op::LmHead => rows(&k.lm_head),
            Op::Launch | Op::Step => (
                "neuron_launch",
                serde_json::json!({
                    "region_host_ms": self.p.region_host_ms,
                    "region_gap_ms": self.p.region_gap_ms,
                    "forward_overhead_ms": self.p.forward_overhead_ms,
                    "step_overhead_ms": self.p.step_overhead_ms,
                }),
            ),
        }
    }

    fn leaf(&mut self, scope: &str, op: Op, forward: usize, region: Region) -> CostNode {
        let (kind, config) = self.kind_config(op);
        let alias = match op {
            Op::Core(_) => "attn",
            Op::GroupFfn(Ffn::Moe) => "shared_expert",
            Op::A2aDispatch | Op::A2aCombine => "all_to_all",
            _ => kind,
        };
        let label_kind = op_label(op);
        let scales = self
            .p
            .kind_time_scale
            .iter()
            .filter(|s| s.kind == kind || s.kind == alias || s.kind == label_kind)
            .map(|s| (s.min_rows, s.factor))
            .collect();
        self.leaves.push(LeafPlan {
            op,
            forward,
            region,
            scales,
        });
        let label = if scope.is_empty() {
            format!("{}.{}", self.name, op_label(op))
        } else {
            format!("{}.{scope}.{}", self.name, op_label(op))
        };
        self.b.leaf(label, kind, config)
    }

    fn forward(&mut self, label: &str, scope: &str, plan: ForwardPlan) -> CostNode {
        let f = self.forwards.len();
        let layers = plan.layers.clone();
        self.forwards.push(plan);
        let tp = self.p.attn_tp;
        let a2a = self.p.moe_dispatch == MoeDispatch::AllToAll;
        let mut parts = Vec::new();
        let mut pro = vec![self.leaf(scope, Op::Embed, f, Region::Embed)];
        if tp > 1 {
            pro.push(self.leaf(scope, Op::EmbedRs, f, Region::Embed));
        }
        parts.push(CostNode::Labeled {
            label: "prologue".into(),
            child: Box::new(CostNode::Sum(pro)),
        });
        for (gi, &(mixer, ffn, n)) in layers.iter().enumerate() {
            let s = format!(
                "{}{}{}_{}",
                scope,
                if scope.is_empty() { "" } else { "." },
                mixer_name(mixer),
                ffn_name(ffn)
            );
            let r = Region::Layer(gi);
            let mut attn = Vec::new();
            if tp > 1 {
                attn.push(Op::AgTp);
            }
            attn.push(Op::Proj);
            let cp = mixer == Mixer::Global
                && (self.p.global_cp > 1 || self.p.attn_tp > 8 && self.p.kv_split);
            if cp {
                attn.push(Op::AgCp);
            }
            attn.push(Op::Core(mixer));
            if cp {
                attn.push(Op::RsCp);
            }
            if tp > 1 {
                attn.push(Op::RsTp);
            }
            let etp = self.p.moe_tp > 1 && ffn == Ffn::Moe;
            let ffn_ops: Vec<Op> = if !a2a {
                let mut v = vec![Op::AgWorld, Op::Ffn(ffn)];
                if etp {
                    v.push(Op::EtpReduce);
                }
                if ffn == Ffn::Moe && self.p.moe_combine_a2a {
                    v.push(Op::A2aCombine);
                }
                v.push(Op::RsWorld);
                v
            } else {
                let mut v = Vec::new();
                if tp > 1 {
                    v.push(Op::FfnAgTp);
                }
                v.push(Op::GroupFfn(ffn));
                if tp > 1 {
                    v.push(Op::FfnRsTp);
                }
                if ffn == Ffn::Moe {
                    v.extend([Op::A2aDispatch, Op::Ffn(Ffn::Moe)]);
                    if etp {
                        v.push(Op::EtpReduce);
                    }
                    v.push(Op::A2aCombine);
                }
                v
            };
            let mut layer = Vec::new();
            for op in attn {
                layer.push(self.leaf(&format!("{s}.attn"), op, f, r));
            }
            for op in ffn_ops {
                layer.push(self.leaf(&format!("{s}.ffn"), op, f, r));
            }
            parts.push(CostNode::Labeled {
                label: format!("{n} x {} + {}", mixer_name(mixer), ffn_name(ffn)),
                child: Box::new(CostNode::Scale {
                    n,
                    child: Box::new(CostNode::Sum(layer)),
                }),
            });
        }
        let mut epi = Vec::new();
        if tp > 1 || self.p.lm_world {
            epi.push(self.leaf(scope, Op::HeadAg, f, Region::Head));
        }
        epi.push(self.leaf(scope, Op::LmHead, f, Region::Head));
        epi.push(self.leaf(scope, Op::Combine, f, Region::Combine));
        parts.push(CostNode::Labeled {
            label: "epilogue".into(),
            child: Box::new(CostNode::Sum(epi)),
        });
        parts.push(self.leaf(scope, Op::Launch, f, Region::None));
        CostNode::Labeled {
            label: label.into(),
            child: Box::new(CostNode::Sum(parts)),
        }
    }
}

fn build_plan(
    name: &str,
    m: &ErgoModelCfg,
    p: &ErgoNeuronParallel,
    k: &Kernels,
) -> (CostTree, Vec<LeafPlan>, Vec<ForwardPlan>) {
    let mut pb = PlanBuilder {
        name: name.to_string(),
        b: CostTreeBuilder::new(),
        leaves: Vec::new(),
        forwards: Vec::new(),
        k,
        p,
    };
    let layers = layer_groups(m);
    let root = vec![
        pb.forward(
            "decode forward",
            "decode",
            ForwardPlan {
                view: View::Decode,
                layers: layers.clone(),
            },
        ),
        pb.forward(
            "prefill forward",
            "prefill",
            ForwardPlan {
                view: View::Prefill,
                layers,
            },
        ),
        pb.leaf("", Op::Step, usize::MAX, Region::None),
    ];
    let tree = pb.b.finish(CostNode::Labeled {
        label: format!(
            "{name} [Trainium2 LNC2, world {} = dp{} x attn tp{}, global cp{}, ep{} x etp{} {:?}, {:?}]",
            p.world,
            p.dp(),
            p.attn_tp,
            p.global_cp,
            p.world / p.moe_tp,
            p.moe_tp,
            p.moe_dispatch,
            p.region_granularity,
        ),
        child: Box::new(CostNode::Sum(root)),
    });
    (tree, pb.leaves, pb.forwards)
}

// ── memory ───────────────────────────────────────────────────────────────────

/// Per-rank HBM bytes by part, and the KV bytes per token.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MemoryReport {
    pub expert_weights: u64,
    pub shared_weights: u64,
    pub dense_weights: u64,
    pub router_weights: u64,
    pub attn_weights: u64,
    pub head_weights: u64,
    /// Global-layer K+V of one token, one copy (all global layers, all KV heads).
    pub global_kv_per_token: u64,
    /// Sliding-window K+V of one token, one copy (all local layers).
    pub local_kv_per_token: u64,
}

impl MemoryReport {
    pub fn weights(&self) -> u64 {
        self.expert_weights
            + self.shared_weights
            + self.dense_weights
            + self.router_weights
            + self.attn_weights
            + self.head_weights
    }
}

pub fn memory_report(m: &ErgoModelCfg, p: &ErgoNeuronParallel) -> MemoryReport {
    let h = u64::from(m.hidden);
    let tp = u64::from(p.attn_tp);
    let world = u64::from(p.world);
    let a2a = p.moe_dispatch == MoeDispatch::AllToAll;
    let moe_layers = u64::from(m.moe_layers());
    let dense_layers = u64::from(m.dense_blocks);
    let hd = u64::from(m.head_dim);
    let local_experts = u64::from(m.num_experts) / world;
    // Routed experts: up [H, I] + down [I, H] FP8 + block scales, per-expert norm fp32.
    let expert = 2 * h * u64::from(m.moe_intermediate);
    let expert_bytes = expert as f64 * (1.0 + p.expert_scale_overhead);
    let expert_weights = (moe_layers * local_experts) as f64 * expert_bytes
        + (moe_layers * local_experts * h * FP32) as f64;
    // Shared expert (BF16): 1/world column shard, or 1/tp under all-to-all.
    let shared_div = if a2a { tp } else { world };
    let shared_weights = moe_layers * 2 * h * u64::from(m.shared_intermediate) * BF16 / shared_div;
    let dense_weights =
        dense_layers * 2 * h * u64::from(m.dense_intermediate) * BF16 / shared_div;
    // Router [H, E] + bias, replicated.
    let router_weights = moe_layers * (h + 1) * u64::from(m.num_experts) * BF16;
    // Attention: wqkv rows for the local q heads and local (repeated) kv heads, wo
    // columns for the local q heads, plus norms.
    let qh = u64::from(m.num_heads) / tp;
    let kvh = u64::from(p.kv_heads_local(m));
    let attn_weights = u64::from(m.num_layers) * ((qh + 2 * kvh) * hd * h + qh * hd * h) * BF16
        + u64::from(m.num_layers) * 6 * h * BF16;
    let vocab_local = u64::from(m.vocab_size).div_ceil(if p.lm_world { world } else { tp });
    let embed = if p.embed_on_host {
        0
    } else {
        vocab_local * h * BF16
    };
    let head_weights = embed + vocab_local * h * BF16 + h * BF16;
    let kv_token = 2 * u64::from(m.num_kv_heads) * hd * BF16;
    let globals = u64::from(m.global_layers());
    MemoryReport {
        expert_weights: expert_weights as u64,
        shared_weights,
        dense_weights,
        router_weights,
        attn_weights,
        head_weights,
        global_kv_per_token: globals * kv_token * u64::from(p.global_kv_bytes) / BF16,
        local_kv_per_token: (u64::from(m.num_layers) - globals) * kv_token,
    }
}

/// The KV layout of one KV partition. Without CP a partition is one DP group
/// (`attn_tp` ranks). With `global_cp` > 1 the worker sees `dp / global_cp`
/// partitions of `attn_tp x global_cp` ranks each: the cp groups pool their
/// HBM (a request's global KV is striped over all of them) and the arch deals
/// the partition's requests and chunks over its DP groups. GQA heads over TP
/// (repeated past the KV head count), stripes over cp.
fn kv_layout(
    m: &ErgoModelCfg,
    mem: &MemoryReport,
    p: &ErgoNeuronParallel,
    fixed_per_rank: u64,
) -> KvCacheLayout {
    let placement = gqa_placement(u64::from(m.num_kv_heads), u64::from(p.attn_tp));
    let cp = p.global_cp;
    let split = p.kv_split_factor(m);
    let global = KvCachePart::per_token("global_kv", mem.global_kv_per_token);
    let global = if split > 1 {
        global.sharded(p.attn_tp)
    } else {
        global.placed(placement)
    };
    KvCacheLayout::new()
        .with_part(global.sharded(cp))
        .with_part(
            // The engine keeps the 4 window pages before every cached page boundary
            // by reference (docs/DESIGN.md "Prefix cache and sliding layers"), so a
            // hit resumes at any boundary: modeled as a window that does not pin
            // resume positions (the hit stands; window bytes are not retained).
            KvCachePart::sliding_window("local_kv", m.window, mem.local_kv_per_token)
                .placed(placement)
                .sharded(cp)
                .not_prefix_reusable(),
        )
        .with_engine(EngineOverhead {
            block_tokens: None,
            fixed_device_bytes: fixed_per_rank * u64::from(p.attn_tp * cp),
        })
}

// ── the model ────────────────────────────────────────────────────────────────

pub struct ErgoNeuronCore {
    pub name: String,
    pub parallel: ErgoNeuronParallel,
    pub memory: MemoryReport,
    model: ErgoModelCfg,
    kernels: Kernels,
    leaves: Vec<LeafPlan>,
    forwards: Vec<ForwardPlan>,
    cost_flat: Vec<FlatCostNode>,
    manifest: CostManifest,
    n_slots: usize,
    kv: KvCacheLayout,
}

impl ErgoNeuronCore {
    pub fn build(
        name: String,
        model: &ErgoModelCfg,
        parallel: ErgoNeuronParallel,
        bridge: &PerfApiBridge,
    ) -> Result<Self> {
        parallel.validate(model)?;
        let memory = memory_report(model, &parallel);
        let reserve = (parallel.hbm_reserve_gb * 1e9) as u64;
        let hbm = (parallel.hbm_per_core_gb * 1e9) as u64;
        let need = memory.weights() + reserve;
        if need > hbm {
            bail!(
                "ergo_neuron_fp8: {:.2} GB weights + {:.2} GB reserve per rank exceed the {:.2} GB \
                 of one LNC2 core (attn_tp {}, {:?})",
                memory.weights() as f64 / 1e9,
                parallel.hbm_reserve_gb,
                parallel.hbm_per_core_gb,
                parallel.attn_tp,
                parallel.moe_dispatch
            );
        }
        let kernels = Kernels::build(&name, model, &parallel, bridge)?;
        let (tree, leaves, forwards) = build_plan(&name, model, &parallel, &kernels);
        let kv = kv_layout(model, &memory, &parallel, memory.weights() + reserve);
        let free = hbm - need;
        tracing::info!(
            "[build] {name}: {} leaf slots; per rank {:.3} GB weights (experts {:.3}, shared {:.3}, \
             dense {:.3}, router {:.3}, attn {:.3}, head {:.3}) + {:.2} GB reserve, free for KV \
             {:.3} GB/rank = {:.1} GB/replica; global KV {} B/token (one copy), local KV {} B/token \
             x window {}\n{}",
            tree.n_slots(),
            memory.weights() as f64 / 1e9,
            memory.expert_weights as f64 / 1e9,
            memory.shared_weights as f64 / 1e9,
            memory.dense_weights as f64 / 1e9,
            memory.router_weights as f64 / 1e9,
            memory.attn_weights as f64 / 1e9,
            memory.head_weights as f64 / 1e9,
            parallel.hbm_reserve_gb,
            free as f64 / 1e9,
            free as f64 * f64::from(parallel.world) / 1e9,
            memory.global_kv_per_token,
            memory.local_kv_per_token,
            model.window,
            tree.describe()
        );
        Ok(Self {
            name,
            memory,
            model: model.clone(),
            kernels,
            leaves,
            forwards,
            cost_flat: tree.flatten(),
            manifest: tree.manifest(),
            n_slots: tree.n_slots(),
            kv,
            parallel,
        })
    }

    fn check_groups(&self, groups: usize) -> Result<(), String> {
        if groups != self.kv_partitions() as usize && groups != 1 {
            return Err(format!(
                "{}: the batch has {groups} attention-DP groups, the arch {}",
                self.name,
                self.parallel.dp()
            ));
        }
        Ok(())
    }

    /// KV partitions the worker sees: DP groups pooled by `global_cp`.
    fn kv_partitions(&self) -> u32 {
        self.parallel.dp() / self.parallel.global_cp
    }

    fn ctx_bucket(&self, n: u32) -> u32 {
        let b = bucket(n.max(1), &self.parallel.context_buckets);
        if b < n || self.parallel.context_buckets.is_empty() {
            n.max(1).div_ceil(128) * 128
        } else {
            b
        }
    }

    /// Pad each forward's group shapes the way the engine compiles them.
    fn shapes(&self, mut target: Vec<GroupStep>) -> [ForwardShape; 2] {
        let p = &self.parallel;
        let dp = p.dp() as usize;
        let mut spmd = p.spmd_padding;
        let parts = self.kv_partitions() as usize;
        if target.len() == parts && dp > parts {
            // Each partition's requests and chunks dealt over its cp DP groups;
            // with `prefill_split` every chunk is cut into one sequence-parallel
            // piece per group (one long chunk uses the whole pooled partition).
            let per = dp / parts;
            target = target
                .iter()
                .flat_map(|g| {
                    let mut g = g.clone();
                    if p.prefill_split && per > 1 {
                        g.chunks = split_chunks(&g.chunks, per as u32);
                    }
                    spread_over_groups(&g, per)
                })
                .collect();
        } else if target.len() == 1 && dp > 1 {
            target = spread_over_groups(&target[0], dp);
            spmd = false;
        }
        let pad_b = |b: u32| -> u32 { bucket_calls(b, &p.decode_buckets).iter().sum() };
        let mean = |sum: u64, rows: u32| -> u32 {
            if rows == 0 {
                0
            } else {
                sum.div_ceil(u64::from(rows)) as u32
            }
        };
        let decode: Vec<GroupShape> = if spmd {
            let b = pad_b(target.iter().map(|g| g.decode_reqs).max().unwrap_or(0));
            let sum: u64 = target.iter().map(|g| g.decode_sum_kv).sum();
            let ctx = mean(sum, b * target.len().max(1) as u32);
            let real: u32 = target.iter().map(|g| g.decode_reqs).sum();
            vec![
                GroupShape {
                    decode_reqs: b,
                    chunks: Vec::new(),
                    context: if p.context_buckets.is_empty() { ctx } else { self.ctx_bucket(ctx) },
                    // real rows of one CP set (the cp groups a global layer gathers)
                    real_decode: real.div_ceil((dp as u32 / p.global_cp).max(1)),
                    max_kv: target.iter().map(|g| g.decode_max_kv).max().unwrap_or(0),
                    mean_kv: mean(sum, real),
                };
                dp
            ]
        } else {
            target
                .iter()
                .map(|g| {
                    let b = pad_b(g.decode_reqs);
                    let ctx = mean(g.decode_sum_kv, b);
                    GroupShape {
                        decode_reqs: b,
                        chunks: Vec::new(),
                        context: if p.context_buckets.is_empty() { ctx } else { self.ctx_bucket(ctx) },
                        real_decode: g.decode_reqs * p.global_cp,
                        max_kv: g.decode_max_kv,
                        mean_kv: mean(g.decode_sum_kv, g.decode_reqs),
                    }
                })
                .collect()
        };
        let pad_chunks = |chunks: &[(u32, u32)]| -> Vec<(u32, u32)> {
            let mut out = Vec::new();
            for &(prefix, append) in chunks {
                let mut start = prefix;
                for t in bucket_calls(append, &p.prefill_buckets) {
                    start += t;
                    out.push((t, self.ctx_bucket(start)));
                }
            }
            out
        };
        let prefill: Vec<GroupShape> = if spmd {
            // Every group runs the largest chunk bucket at the furthest end.
            let all: Vec<Vec<(u32, u32)>> = target.iter().map(|g| pad_chunks(&g.chunks)).collect();
            let n = all.iter().map(Vec::len).max().unwrap_or(0);
            let mut chunks = Vec::new();
            for i in 0..n {
                let (t, c) = all
                    .iter()
                    .filter_map(|v| {
                        let mut v = v.clone();
                        v.sort_by(|a, b| b.0.cmp(&a.0));
                        v.get(i).copied()
                    })
                    .fold((0, 0), |(t, c), x| (t.max(x.0), c.max(x.1)));
                chunks.push((t, c));
            }
            vec![
                GroupShape {
                    decode_reqs: 0,
                    chunks,
                    context: 0,
                    ..Default::default()
                };
                dp
            ]
        } else {
            target
                .iter()
                .map(|g| GroupShape {
                    decode_reqs: 0,
                    chunks: pad_chunks(&g.chunks),
                    context: 0,
                    ..Default::default()
                })
                .collect()
        };
        let real_decode = target.iter().map(|g| g.decode_reqs).sum();
        let real_prefill = target
            .iter()
            .flat_map(|g| g.chunks.iter().map(|c| c.1))
            .sum();
        [
            ForwardShape {
                groups: decode,
                real: real_decode,
            },
            ForwardShape {
                groups: prefill,
                real: real_prefill,
            },
        ]
    }

    fn eval_op(
        &self,
        plan: &LeafPlan,
        shape: &ForwardShape,
        record: bool,
    ) -> (LeafMetrics, Option<SlotInput>) {
        let k = &self.kernels;
        let p = &self.parallel;
        let m = &self.model;
        let tp = p.attn_tp;
        let cp = p.global_cp;
        let row_bytes = u64::from(m.hidden) * BF16;
        let factor = match self.forwards[plan.forward].view {
            View::Prefill => p.prefill_device_factor,
            View::Decode => p.region_device_factor,
        };
        let scale = |rows: u32| -> f32 {
            plan.scales
                .iter()
                .filter(|(min_rows, _)| rows >= *min_rows)
                .map(|(_, f)| f)
                .product::<f32>()
                * factor
        };
        let comm_scale = |rows: u32| -> f32 {
            plan.scales
                .iter()
                .filter(|(min_rows, _)| rows >= *min_rows)
                .map(|(_, f)| f)
                .product::<f32>()
        };
        let mut input = None;
        let mut note = |i: SlotInput| {
            if record && input.is_none() {
                input = Some(i);
            }
        };
        let mut worst = LeafMetrics::ZERO;
        let mut take = |m: LeafMetrics| {
            if m.m.time_ms > worst.m.time_ms || worst.m.time_ms == 0.0 && m.m.time_ms > 0.0 {
                worst = m;
            }
        };
        let rows_eval = |r: &Rows, n: u32, note: &mut dyn FnMut(SlotInput)| -> LeafMetrics {
            note(r.input_at(n));
            if n == 0 {
                return LeafMetrics::ZERO;
            }
            let mut x = r.eval_at(n);
            x.m.time_ms *= scale(n);
            x
        };
        let pair_eval =
            |r: &Pair, n: u32, c: u32, note: &mut dyn FnMut(SlotInput)| -> LeafMetrics {
                note(r.input_at((n, c)));
                if n == 0 {
                    return LeafMetrics::ZERO;
                }
                let mut x = r.eval_at((n, c.max(1)));
                x.m.time_ms *= scale(n);
                x
            };
        let comm_eval = |c: &Option<Comm>,
                         bytes: u64,
                         rows: u32,
                         note: &mut dyn FnMut(SlotInput)|
         -> LeafMetrics {
            match c {
                Some(c) => {
                    note(c.input_at(bytes));
                    if bytes == 0 {
                        LeafMetrics::ZERO
                    } else {
                        let mut x = c.eval_at(bytes);
                        x.m.time_ms *= comm_scale(rows);
                        x
                    }
                }
                None => LeafMetrics::ZERO,
            }
        };
        let gathered = shape.gathered();
        let world = Some(k.ag_world.clone());
        if p.fused_coll
            && self.forwards[plan.forward].view == View::Decode
            && matches!(plan.region, Region::Layer(_))
            && matches!(
                plan.op,
                Op::AgTp
                    | Op::RsTp
                    | Op::AgCp
                    | Op::RsCp
                    | Op::AgWorld
                    | Op::RsWorld
                    | Op::A2aCombine
                    | Op::A2aDispatch
                    | Op::EtpReduce
                    | Op::FfnAgTp
                    | Op::FfnRsTp
            )
        {
            let rows = shape.groups.iter().map(|g| g.decode_reqs).max().unwrap_or(0);
            let mut x = LeafMetrics::ZERO;
            if rows > 0 {
                let (local, global, moe) = fused_coll_ab(rows, p.moe_tp);
                let Region::Layer(gi) = plan.region else { unreachable!() };
                let (mixer, _, _) = self.forwards[plan.forward].layers[gi];
                x.m.time_ms = match plan.op {
                    Op::RsTp => match mixer {
                        Mixer::Local => local.0,
                        Mixer::Global => global.0,
                    },
                    Op::RsWorld => moe.0 * p.coll_moe_a_scale,
                    _ => 0.0,
                } * comm_scale(rows)
                    * p.coll_a_scale;
            }
            return (x, None);
        }
        let qh = u64::from(m.num_heads / tp);
        let kvh = u64::from(p.kv_heads_local(m));
        let hd = u64::from(m.head_dim);
        match plan.op {
            Op::Embed => {
                for g in &shape.groups {
                    take(rows_eval(&k.embed, g.rows(), &mut note));
                }
                if self.forwards[plan.forward].view == View::Decode && p.decode_embed_ms > 0.0 {
                    // Engine embed region per decode step (j234/j239, incl. its world
                    // collectives), plus the unattributed per-step device term.
                    worst.m.time_ms = p.decode_embed_ms + p.decode_step_extra_ms;
                }
            }
            Op::EmbedRs | Op::RsTp | Op::FfnRsTp => {
                for g in &shape.groups {
                    take(comm_eval(
                        &k.rs_tp,
                        u64::from(g.rows()) * row_bytes,
                        g.rows(),
                        &mut note,
                    ));
                }
            }
            Op::HeadAg if p.lm_world => {
                let own = shape
                    .groups
                    .iter()
                    .map(|g| g.sample_rows().div_ceil(tp))
                    .max()
                    .unwrap_or(0);
                let all: u32 = shape.groups.iter().map(GroupShape::sample_rows).sum();
                take(comm_eval(&world, u64::from(own) * row_bytes, all, &mut note));
            }
            Op::AgTp | Op::HeadAg | Op::FfnAgTp => {
                for g in &shape.groups {
                    let rows = if plan.op == Op::HeadAg {
                        g.sample_rows()
                    } else {
                        g.rows()
                    };
                    take(comm_eval(
                        &k.ag_tp,
                        u64::from(rows.div_ceil(tp)) * row_bytes,
                        rows,
                        &mut note,
                    ));
                }
            }
            Op::Proj => {
                for g in &shape.groups {
                    take(rows_eval(&k.proj, g.rows(), &mut note));
                }
            }
            Op::AgCp | Op::RsCp => {
                // q (+ the new k/v rows) of the cp groups' rows for this rank's
                // heads; back: partial o + LSE per head.
                for g in &shape.groups {
                    let rows = u64::from(g.rows());
                    let (c, bytes) = if plan.op == Op::AgCp {
                        (&k.ag_cp, rows * (qh + 2 * kvh) * hd * BF16)
                    } else {
                        (
                            &k.rs_cp,
                            u64::from(cp * p.kv_split_factor(m)) * rows * qh * (hd * BF16 + FP32),
                        )
                    };
                    take(comm_eval(c, bytes, g.rows(), &mut note));
                }
            }
            Op::Core(mixer) => {
                for g in &shape.groups {
                    let mut x = LeafMetrics::ZERO;
                    let (dec, pre, stripe) = match mixer {
                        Mixer::Local => (&k.local_decode, &k.local_prefill, 1),
                        Mixer::Global => (
                            &k.global_decode,
                            &k.global_prefill,
                            cp * p.kv_split_factor(m),
                        ),
                    };
                    if g.decode_reqs > 0 {
                        let c = match mixer {
                            Mixer::Local => g.context.min(m.window),
                            Mixer::Global => g.context.div_ceil(stripe),
                        };
                        // Global: every rank reads its stripe for the rows of the cp groups.
                        let rows = match mixer {
                            Mixer::Local => g.decode_reqs,
                            Mixer::Global => g.decode_reqs * cp,
                        };
                        let mut y = pair_eval(dec, rows, c, &mut note);
                        if mixer == Mixer::Global && p.decode_fold_model {
                            // j178: decode_gather over per-rank key lists bucketed to
                            // 16k folds, ~0.93 ms per M (row x bucketed key).
                            const FOLD: u64 = 16_384;
                            let st = u64::from(stripe);
                            let rk = |kv: u32| u64::from(kv).div_ceil(st);
                            let rows = if p.skip_padded_rows {
                                u64::from(g.real_decode.max(1))
                            } else {
                                u64::from(g.decode_reqs) * u64::from(cp)
                            };
                            let keys = if p.per_row_folds {
                                (rk(g.mean_kv) + FOLD / 2).max(FOLD)
                            } else {
                                rk(g.max_kv).div_ceil(FOLD).max(1) * FOLD
                            };
                            y.m.time_ms = (0.03 + 0.93e-6 * (rows * keys) as f32) * scale(rows as u32);
                        }
                        if mixer == Mixer::Global {
                            // FP8 KV: half the KV bytes (`kv_attn_scale` > 0 overrides, e.g.
                            // 1.0 when FP8 dequant offsets the saving), plus the per-layer
                            // extra of the gated-split layout (j364: 8 stripes + dequant).
                            y.m.time_ms *= if p.kv_attn_scale > 0.0 {
                                p.kv_attn_scale
                            } else {
                                f32::from(p.global_kv_bytes as u16) / 2.0
                            };
                            y.m.time_ms += p.global_layer_extra_ms;
                        }
                        x.add(y);
                    }
                    for &(t, c) in &g.chunks {
                        let mut y = match mixer {
                            Mixer::Local => pair_eval(pre, t, c, &mut note),
                            Mixer::Global => pair_eval(pre, t, c.div_ceil(stripe), &mut note),
                        };
                        // Under CP every rank serves the cp groups' chunks over its stripe.
                        // (A KV-split rank runs all 8 query heads of its KV head over its
                        // stripe: stripe x the tq-head row.)
                        y.m.time_ms *= stripe as f32;
                        if mixer == Mixer::Global && stripe > 1 {
                            // KV-parallel prefill overhead (j51: 1.45x, fix planned).
                            y.m.time_ms *= p.cp_prefill_overhead;
                        }
                        // Per-chunk fixed region work measured on the engine (j186:
                        // cp_pre_out / chunk / qkv on global layers, local prefill).
                        y.m.time_ms += match mixer {
                            Mixer::Global => p.global_prefill_fixed_ms,
                            Mixer::Local => p.local_prefill_fixed_ms,
                        } * t as f32 / 1024.0;
                        x.add(y);
                    }
                    take(x);
                }
            }
            Op::AgWorld => {
                let own = shape
                    .groups
                    .iter()
                    .map(|g| g.rows().div_ceil(tp))
                    .max()
                    .unwrap_or(0);
                let mut x = comm_eval(&world, u64::from(own) * row_bytes, gathered, &mut note);
                if p.world == 64 && own > 0 {
                    x.m.time_ms = ag_world_ms(u64::from(own) * row_bytes) * comm_scale(gathered);
                }
                take(x);
            }
            Op::Ffn(ffn) => {
                let (r, n) = match ffn {
                    Ffn::Moe => (&k.moe, if shape.real > 0 { shape.real } else { gathered }),
                    Ffn::Dense => (&k.dense, gathered),
                };
                let mut x = rows_eval(r, n, &mut note);
                if ffn == Ffn::Moe
                    && self.forwards[plan.forward].view == View::Decode
                    && p.decode_moe_ms > 0.0
                    && n > 0
                {
                    // NKI decode MoE measured per layer in chained blocks (j226/j238),
                    // plus a per-gathered-row slope (j322 / j338: 1 -> 32 rows).
                    x.m.time_ms = p.decode_moe_ms + p.decode_moe_row_ms * n as f32;
                }
                if ffn == Ffn::Moe
                    && self.forwards[plan.forward].view == View::Prefill
                    && p.prefill_moe_ms_per_k > 0.0
                    && gathered > 0
                {
                    // Engine prefill MoE priced per 1k gathered (padded) rows: the
                    // torch MoE (j186: 26.5 ms per layer for 4 x 1024 rows) or nki2.
                    x.m.time_ms = p.prefill_moe_ms_per_k * gathered as f32 / 1000.0;
                }
                take(x);
            }
            Op::GroupFfn(ffn) => {
                let r = match (ffn, &k.shared) {
                    (Ffn::Moe, Some(s)) => s,
                    _ => &k.dense,
                };
                for g in &shape.groups {
                    take(rows_eval(r, g.rows(), &mut note));
                }
            }
            Op::RsWorld => {
                let bytes = u64::from(gathered) * row_bytes;
                let mut x = comm_eval(&Some(k.rs_world.clone()), bytes, gathered, &mut note);
                if p.world == 64 && bytes > 0 {
                    x.m.time_ms = rs_world_ms(bytes) * comm_scale(gathered);
                }
                take(x);
            }
            Op::A2aCombine if p.moe_dispatch == MoeDispatch::AllGather => {
                // Per-route bf16 outputs of this rank's experts back to the owners.
                let n = if shape.real > 0 { shape.real } else { gathered };
                let routes =
                    (u64::from(n) * u64::from(m.top_k)).div_ceil(u64::from(p.world)) * 13 / 10 + 1;
                let send = routes * row_bytes;
                let mut x = comm_eval(&world, send / u64::from(p.world).max(1), n, &mut note);
                x.m.time_ms = a2a_world_ms(send) * p.a2a_factor * comm_scale(n);
                take(x);
            }
            Op::A2aDispatch | Op::A2aCombine => {
                // Each rank sends its own rows' top-k routes: an all-gather of
                // the same per-rank bytes over the world, times a2a_factor.
                let own = shape
                    .groups
                    .iter()
                    .map(|g| g.rows().div_ceil(tp))
                    .max()
                    .unwrap_or(0);
                let send = u64::from(own) * u64::from(m.top_k) * row_bytes;
                let mut x = comm_eval(&world, send / u64::from(p.world).max(1), gathered, &mut note);
                x.m.time_ms = a2a_world_ms(send) * p.a2a_factor * comm_scale(gathered);
                take(x);
            }
            Op::EtpReduce => {
                // The busiest EP group's routes x 8192 fp32, all-reduced over moe_tp.
                let n = if shape.real > 0 { shape.real } else { gathered };
                let ep = u64::from(p.world / p.moe_tp);
                let routes = (u64::from(n) * u64::from(m.top_k)).div_ceil(ep) * 3 / 2 + 1;
                let bytes = routes * u64::from(m.hidden) * FP32;
                let mut x = comm_eval(&k.rs_etp, bytes, n, &mut note);
                x.add(comm_eval(&k.ag_etp, bytes / u64::from(p.moe_tp), n, &mut note));
                take(x);
            }
            Op::LmHead => {
                if p.lm_world {
                    let all: u32 = shape.groups.iter().map(GroupShape::sample_rows).sum();
                    take(rows_eval(&k.lm_head, all, &mut note));
                } else {
                    for g in &shape.groups {
                        take(rows_eval(&k.lm_head, g.sample_rows(), &mut note));
                    }
                }
            }
            Op::Combine => {
                for g in &shape.groups {
                    let n = u64::from(g.sample_rows());
                    let mut x = comm_eval(&k.ag_tp, n * 8, g.sample_rows(), &mut note);
                    x.add(comm_eval(&world, n * 4, g.sample_rows(), &mut note));
                    take(x);
                }
            }
            Op::Launch | Op::Step => unreachable!("priced per forward"),
        }
        (worst, input)
    }

    fn forward_launch(&self, f: usize, regions: &[(f32, u32)], decode_rows: u32) -> (f32, u32) {
        let p = &self.parallel;
        let fw = &self.forwards[f];
        if fw.view == View::Prefill && p.prefill_block_layers > 0 {
            // Prefill regions of `prefill_block_layers` layers (+ embed, head,
            // combine), each paying `prefill_region_ms` of launch / sync / skew in
            // series with its device time (fitted on the engine, j143 / j169).
            let per_layer = if p.prefill_block_layers == 1 {
                p.prefill_regions_per_layer
            } else {
                1.0
            };
            let n = (fw.layer_count().div_ceil(p.prefill_block_layers) as f32 * per_layer).round()
                as u32
                + 3;
            return (n as f32 * p.prefill_region_ms + p.forward_overhead_ms, n);
        }
        let h = p.region_host_ms;
        let gap = p.region_gap_ms;
        let layer_regions = match p.region_granularity {
            RegionGranularity::Layer => fw.layer_count(),
            RegionGranularity::Block => fw.layer_count().div_ceil(p.block_layers),
        };
        let n_regions = layer_regions + 3;
        let device: f32 = regions.iter().map(|&(d, n)| d * n as f32).sum();
        let floored = match p.region_granularity {
            RegionGranularity::Layer => regions
                .iter()
                .map(|&(d, n)| n as f32 * (d + gap).max(h))
                .sum::<f32>(),
            RegionGranularity::Block => (device + n_regions as f32 * gap).max(n_regions as f32 * h),
        };
        let host = n_regions as f32 * h + p.forward_overhead_ms;
        // Fused decode collectives: `b` once per collective-bearing region (the
        // region's largest `b` among its layer kinds).
        let mut skew = 0.0;
        if fw.view == View::Decode
            && decode_rows > 0
            && p.decode_layer_overhead_ms > 0.0
            && p.region_granularity == RegionGranularity::Layer
        {
            // Per-layer decode regions (block = 1): launch + sync + in-region
            // collective skew per layer, fitted to j322 / j338.
            skew = fw.layer_count() as f32 * p.decode_layer_overhead_ms;
        } else if p.fused_coll && fw.view == View::Decode && decode_rows > 0 {
            let (local, global, moe) = fused_coll_ab(decode_rows, p.moe_tp);
            let (local, global, moe) = (
                (local.0, local.1 * p.coll_b_scale),
                (global.0, global.1 * p.coll_b_scale),
                (moe.0, moe.1 * p.coll_b_scale),
            );
            skew = match p.region_granularity {
                RegionGranularity::Layer => fw
                    .layers
                    .iter()
                    .map(|&(mx, _, n)| {
                        let a = if mx == Mixer::Global { global.1 } else { local.1 };
                        n as f32 * a.max(moe.1)
                    })
                    .sum(),
                RegionGranularity::Block => {
                    let has_global = fw.layers.iter().any(|l| l.0 == Mixer::Global);
                    let bmax = if has_global && p.block_layers >= 4 {
                        global.1.max(moe.1)
                    } else {
                        local.1.max(moe.1)
                    };
                    layer_regions as f32 * bmax
                }
            };
        }
        ((floored - device) + (host - floored).max(0.0) + skew, n_regions)
    }

    fn eval(
        &self,
        target: Vec<GroupStep>,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        mut inputs: Option<&mut Vec<SlotInput>>,
    ) -> LeafMetrics {
        slots.clear();
        slots.resize(self.n_slots, LeafMetrics::ZERO);
        let record = inputs.is_some();
        if let Some(v) = inputs.as_deref_mut() {
            v.clear();
        }
        let spec = target.iter().any(|g| g.decode_reqs > 0 && g.query_len > 1);
        let shapes = self.shapes(target);
        let empty = ForwardShape::default();
        let view_index = |v: View| match v {
            View::Decode => 0,
            View::Prefill => 1,
        };
        let mut region_dev: Vec<Vec<f32>> = self
            .forwards
            .iter()
            .map(|f| vec![0.0; f.layers.len() + 3])
            .collect();
        let mut any = false;
        for (slot, plan) in self.leaves.iter().enumerate() {
            match plan.op {
                Op::Launch => {
                    let f = plan.forward;
                    let fw = &self.forwards[f];
                    let runs = shapes[view_index(fw.view)].runs();
                    let rd = &region_dev[f];
                    let mut regions: Vec<(f32, u32)> = vec![(rd[0], 1)];
                    for (gi, l) in fw.layers.iter().enumerate() {
                        regions.push((rd[1 + gi], l.2));
                    }
                    regions.push((rd[fw.layers.len() + 1], 1));
                    regions.push((rd[fw.layers.len() + 2], 1));
                    let (t, n) = if runs {
                        any = true;
                        let rows = shapes[view_index(fw.view)]
                            .groups
                            .iter()
                            .map(|g| g.decode_reqs)
                            .max()
                            .unwrap_or(0);
                        self.forward_launch(f, &regions, rows)
                    } else {
                        (0.0, 0)
                    };
                    slots[slot].m.time_ms = t;
                    if let Some(v) = inputs.as_deref_mut() {
                        v.push(SlotInput::from(NeuronLaunchLog {
                            regions: n,
                            forward: f as u32,
                        }));
                    }
                }
                Op::Step => {
                    if let Some(v) = inputs.as_deref_mut() {
                        v.push(SlotInput::from(NeuronLaunchLog {
                            regions: 0,
                            forward: u32::MAX,
                        }));
                    }
                }
                _ => {
                    let fw = &self.forwards[plan.forward];
                    let shape = &shapes[view_index(fw.view)];
                    let shape = if shape.runs() { shape } else { &empty };
                    let (m, input) = self.eval_op(plan, shape, record);
                    let ri = match plan.region {
                        Region::Embed => 0,
                        Region::Layer(g) => 1 + g,
                        Region::Head => fw.layers.len() + 1,
                        Region::Combine => fw.layers.len() + 2,
                        Region::None => unreachable!("compute leaves have a region"),
                    };
                    region_dev[plan.forward][ri] += m.m.time_ms;
                    slots[slot] = m;
                    if let Some(v) = inputs.as_deref_mut() {
                        v.push(input.unwrap_or_else(|| {
                            SlotInput::from(NeuronLaunchLog {
                                regions: 0,
                                forward: plan.forward as u32,
                            })
                        }));
                    }
                }
            }
        }
        if let Some(slot) = self.leaves.iter().position(|l| l.op == Op::Step) {
            slots[slot].m.time_ms = if any {
                self.parallel.step_overhead_ms
                    + self.parallel.host_step_ms
                    + if spec {
                        self.parallel.verify_extra_ms + self.parallel.drafter_ms
                    } else {
                        0.0
                    }
            } else {
                0.0
            };
        }
        CostTree::aggregate(&self.cost_flat, slots, scratch)
    }
}

/// Each `(prefix, append)` chunk as `n` consecutive pieces (rounded up to 128).
fn split_chunks(chunks: &[(u32, u32)], n: u32) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    for &(prefix, append) in chunks {
        let piece = append.div_ceil(n).div_ceil(128).max(1) * 128;
        let mut done = 0;
        while done < append {
            let t = piece.min(append - done);
            out.push((prefix + done, t));
            done += t;
        }
    }
    out
}

fn spread_over_groups(one: &GroupStep, dp: usize) -> Vec<GroupStep> {
    let mut groups = vec![
        GroupStep {
            decode_max_kv: one.decode_max_kv,
            query_len: one.query_len,
            ..Default::default()
        };
        dp
    ];
    for i in 0..one.decode_reqs as usize {
        groups[i % dp].decode_reqs += 1;
    }
    let per = one.decode_sum_kv / u64::from(one.decode_reqs.max(1));
    for g in &mut groups {
        g.decode_sum_kv = per * u64::from(g.decode_reqs);
    }
    let mut chunks = one.chunks.clone();
    chunks.sort_by(|a, b| b.1.cmp(&a.1));
    for (i, c) in chunks.into_iter().enumerate() {
        groups[i % dp].chunks.push(c);
    }
    for g in &mut groups {
        if g.decode_reqs == 0 {
            g.decode_max_kv = 0;
        }
    }
    groups
}

fn unified_targets(batch: &UnifiedArchInput) -> Vec<GroupStep> {
    batch
        .groups
        .iter()
        .map(|g| GroupStep {
            decode_reqs: g.decode_kv_lens.len() as u32,
            query_len: 1,
            decode_max_kv: g.decode_kv_lens.iter().copied().max().unwrap_or(0),
            decode_sum_kv: g.decode_kv_lens.iter().map(|&k| u64::from(k)).sum(),
            chunks: g.prefill_chunk_pairs.clone(),
        })
        .collect()
}

/// Ergo on Trainium2 (no MTP).
pub struct ErgoNeuronFp8Model {
    pub core: ErgoNeuronCore,
}

impl IterwiseUnifiedModel for ErgoNeuronFp8Model {
    fn logs_decode_kv_lens(&self) -> bool {
        true
    }

    fn check_input(&self, batch: &UnifiedArchInput) -> Result<(), String> {
        self.core.check_groups(batch.groups.len())
    }

    fn eval_iter(
        &self,
        batch: &UnifiedArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
    ) -> LeafMetrics {
        self.core.eval(unified_targets(batch), slots, scratch, None)
    }

    fn eval_iter_with_inputs(
        &self,
        batch: &UnifiedArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>,
    ) -> LeafMetrics {
        self.core
            .eval(unified_targets(batch), slots, scratch, Some(inputs))
    }

    fn cost_log_manifest(&self) -> CostManifest {
        self.core.manifest.clone()
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.core.kv.clone()
    }

    fn gpus_per_replica(&self) -> u16 {
        self.core.parallel.world as u16
    }

    fn num_attn_dp_groups(&self) -> u16 {
        self.core.kv_partitions() as u16
    }
}

/// DSPARK verify: the k + 1 verify rows of a request are spread one per DP
/// group by the engine, so the step's device shape is the 1-token decode's;
/// the measured verify excess and the drafter are charged per step
/// (`verify_extra_ms`, `drafter_ms`). Acceptance comes from the trace.
fn speculative_targets(batch: &SpeculativeArchInput) -> Vec<GroupStep> {
    batch
        .groups
        .iter()
        .map(|g| GroupStep {
            decode_reqs: g.decode_requests.len() as u32,
            query_len: g
                .decode_requests
                .iter()
                .map(|r| r.query_len)
                .max()
                .unwrap_or(1)
                .max(1),
            decode_max_kv: g.decode_requests.iter().map(|r| r.kv_len).max().unwrap_or(0),
            decode_sum_kv: g.decode_requests.iter().map(|r| u64::from(r.kv_len)).sum(),
            chunks: g.prefill_chunk_pairs.clone(),
        })
        .collect()
}

/// Ergo on Trainium2 with DSPARK speculative decoding.
pub struct ErgoNeuronFp8SpeculativeModel {
    pub core: ErgoNeuronCore,
}

impl SpeculativeUnifiedModel for ErgoNeuronFp8SpeculativeModel {
    fn check_input(&self, batch: &SpeculativeArchInput) -> Result<(), String> {
        if batch.draft_tokens != self.core.parallel.draft_tokens {
            return Err(format!(
                "{}: built for {} draft tokens, the batch drafts {}",
                self.core.name, self.core.parallel.draft_tokens, batch.draft_tokens
            ));
        }
        self.core.check_groups(batch.groups.len())
    }

    fn eval_speculative_iter(
        &self,
        batch: &SpeculativeArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
    ) -> LeafMetrics {
        self.core.eval(speculative_targets(batch), slots, scratch, None)
    }

    fn eval_speculative_iter_with_inputs(
        &self,
        batch: &SpeculativeArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>,
    ) -> LeafMetrics {
        self.core
            .eval(speculative_targets(batch), slots, scratch, Some(inputs))
    }

    fn cost_log_manifest(&self) -> CostManifest {
        self.core.manifest.clone()
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.core.kv.clone()
    }

    fn max_model_len(&self) -> u32 {
        self.core.parallel.max_model_len
    }

    fn gpus_per_replica(&self) -> u16 {
        self.core.parallel.world as u16
    }

    fn num_attn_dp_groups(&self) -> u16 {
        self.core.kv_partitions() as u16
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> ErgoModelCfg {
        ErgoModelCfg::from_json(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config/ergo.json"),
        )
        .unwrap()
    }

    #[test]
    fn layer_groups_follow_the_checkpoint() {
        let m = model();
        assert_eq!(m.global_layers(), 16);
        assert_eq!(
            layer_groups(&m),
            [
                (Mixer::Local, Ffn::Dense, 1),
                (Mixer::Local, Ffn::Moe, 47),
                (Mixer::Global, Ffn::Moe, 16)
            ]
        );
    }

    #[test]
    fn memory_fits_tp8_not_tp2() {
        let m = model();
        let p = ErgoNeuronParallel::default_for("AWS Trainium2 LNC2");
        let mem = memory_report(&m, &p);
        // 63 layers x 4 local experts x 2 x 8192 x 4096 FP8 (+ per-channel scales) ~ 16.93 GB.
        assert!((mem.expert_weights as f64 / 1e9 - 16.93).abs() < 0.05);
        assert_eq!(mem.global_kv_per_token, 16 * 2 * 8 * 128 * 2);
        assert!(mem.weights() as f64 / 1e9 < 25.77 - 2.5);
        let mut p2 = p.clone();
        p2.attn_tp = 2;
        assert!(memory_report(&m, &p2).weights() as f64 / 1e9 > 25.77);
    }
}
