//! DeepSeek-V4.1-Flash MoE FFN as DeepInfer runs it under DP attention + EP
//! experts (DeepInfer a679bb8, `model_executor/models/v4_modules/mlp.py`
//! `mega_moe_forward`, 528-559), one layer over every DP rank.
//!
//! ```text
//! per rank   entry mHC (DeepGEMM `mega_mhc`, `sf_layout = mega_moe`: its FP8
//!            output and scales go straight into the DeepGEMM symmetric
//!            buffer) -> DeepGEMM mega gate (router GEMM, scoring, top-k,
//!            EPLB slot map in one launch)
//! group      DeepGEMM fp8_fp4_mega_moe: dispatch, routed experts, the fused
//!            shared expert and the combine in one kernel over the EP group
//! ```
//!
//! The mega MoE kernel returns routed + shared, so there is no separate shared
//! expert, all-gather, reduce-scatter or residual add (DeepInfer capture,
//! `wt-dsv41-deepinfer/logs/20261114_2_deepinfer_prefill/nsys`). Its EP group
//! synchronizes inside the kernel, so the group section is one leaf priced at
//! the busiest rank's token count, with every slot's rows drawn from the
//! routed demand under DeepInfer's EPLB placement.
//!
//! DeepInfer's `hc.py` has no mHC side stream, so there is no overlap
//! boundary: the entry is always the one `mega_mhc` launch.
//!
//! vLLM's `moe_backend: deep_gemm_mega_moe` reuses this worklet for the gate
//! and the group kernel only. vLLM's decoder layer picks its mHC entry without
//! regard to the MoE backend (`models/deepseek_v41/nvidia/model.py`,
//! `mhc_pre_delayed_*`), so that path keeps vLLM's entry and its side-stream
//! mHC coefficients ([`VllmMhcEntry`]).

use std::sync::Arc;

use super::deepseek_v41_common::{eval_or_zero, MhcOverlapBoundary, MhcOverlapBoundaryResolved};
use super::deepseek_v41_moe_ffn_dp_ep::{
    DeepseekV41MoeFfnDpEpWorkletInput, DeepseekV41MoeFfnDpRankInput,
};
use crate::op::moe::MegaMoeLayersOp;
use crate::op::Op;
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::expert_placement::SlotPlacement;
use crate::timing::kernels::mega_mhc::SF_LAYOUT_MEGA_MOE;
use crate::timing::kernels::{
    ElementwiseKernel, ElementwiseKernelConfig, ElementwiseKernelInput, MegaGateKernel,
    MegaGateKernelConfig, MegaGateKernelInput, MegaMhcKernel, MegaMhcKernelConfig,
    MegaMhcKernelInput, MegaMoeKernelConfig, MegaMoeKernelInput, MhcFusedPostPreRmsNormKernel,
    MhcRmsNormKernelConfig, MhcRmsNormKernelInput, SingleGemmKernel, SingleGemmKernelConfig,
    SingleGemmKernelInput,
};
use crate::timing::{BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, PerfApiBridge};
use crate::timing::{LeafMetrics, Probe};

#[derive(Clone, Debug)]
pub struct DeepseekV41MegaMoeFfnDpEpWorkletConfig {
    pub ep_size: u32,
    pub hidden_size: Dim,
    pub hc_mult: u32,
    /// Logical routed experts: the gate's output width.
    pub num_logical_experts: Dim,
    /// Physical expert slots over the EP group: logical experts plus the EPLB
    /// redundant copies (DeepInfer `num_extra_experts`).
    pub num_physical_experts: u32,
    pub num_shared_experts: u32,
    pub top_k: u32,
    /// The router's scoring function (the model config's `scoring_func`).
    pub scoring_func: String,
    pub moe_intermediate_size: Dim,
    /// One rank's token budget: the mega MoE symmetric buffer's capacity.
    pub max_rank_tokens: u32,
    pub gpu_name: String,
    /// DeepGEMM `mega_mhc`.
    pub mhc_backends: Vec<&'static str>,
    pub mega_gate_backends: Vec<&'static str>,
    pub mega_moe_backends: Vec<&'static str>,
    /// Each layer this body stands for, its routed demand over the logical
    /// experts; with the placement it sets every rank's rows in that layer.
    pub layer_demands: Vec<ExpertDemand>,
    pub placement: SlotPlacement,
    /// Price the group kernel at the mean of the ranks' scheduled token counts
    /// instead of the busiest rank's rows. vLLM's `DeepGemmMegaMoEExperts` skips padding
    /// rows (`VLLM_MOE_SKIP_PADDING`, on by default), so every rank's slots
    /// see the group's real rows, about `top_k / num_experts` of the total
    /// each; the profile's per-rank count is uniform, so the mean carries the
    /// same total. DeepInfer routes its padding, so it prices the busiest.
    pub price_mean_rank: bool,
    /// With `price_mean_rank`: the shared expert's kernels at TP1 (gate/up
    /// GEMM, act-and-mul, down GEMM). The mega kernel runs the shared expert
    /// on each rank's own tokens, so the busiest rank does more of it than the
    /// mean the kernel is priced at; the excess, `k(busiest) - k(mean)` per
    /// kernel, is charged after the kernel.
    pub own_token_shared: Option<OwnTokenShared>,
    /// `Some` on vLLM's mega MoE path: the entry is vLLM's own mHC entry and
    /// side-stream coefficients, not DeepInfer's `mega_mhc`.
    pub vllm_entry: Option<VllmMhcEntry>,
}

/// vLLM's FFN entry (from `DeepseekV41MoeFfnEpWorklet::resolve_config`), for
/// [`DeepseekV41MegaMoeFfnDpEpWorkletConfig::vllm_entry`].
#[derive(Clone, Debug)]
pub struct VllmMhcEntry {
    pub entry: MhcRmsNormKernelConfig,
    pub mhc_overlap: MhcOverlapBoundaryResolved,
}

/// The FFN entry this worklet charges.
pub enum MegaFfnEntry {
    /// DeepInfer: one DeepGEMM `mega_mhc` launch.
    Mega(Op<MegaMhcKernel>),
    /// vLLM: the fused post-pre mHC launch, or the overlap path's caller-stream
    /// half with its coefficients on the side stream beside the exchange.
    Vllm {
        entry: Op<MhcFusedPostPreRmsNormKernel>,
        mhc_overlap: MhcOverlapBoundary,
    },
}

/// The shared expert's kernel configs, for [`DeepseekV41MegaMoeFfnDpEpWorkletConfig::own_token_shared`].
#[derive(Clone, Debug)]
pub struct OwnTokenShared {
    pub gate_up: SingleGemmKernelConfig,
    pub act: ElementwiseKernelConfig,
    pub down: SingleGemmKernelConfig,
}

#[derive(Clone, Debug)]
pub struct DeepseekV41MegaMoeFfnDpEpWorkletResolved {
    pub raw_cfg: DeepseekV41MegaMoeFfnDpEpWorkletConfig,
    pub entry: MegaMhcKernelConfig,
    pub gate: MegaGateKernelConfig,
    /// One config per layer the body stands for.
    pub mega_moe: Vec<MegaMoeKernelConfig>,
}

pub struct DeepseekV41MegaMoeFfnDpEpWorklet {
    pub name: String,
    pub entry: MegaFfnEntry,
    pub gate: Op<MegaGateKernel>,
    pub mega_moe: MegaMoeLayersOp,
    /// `Some` with [`OwnTokenShared`]: the busiest rank's excess shared expert.
    pub excess_shared: Option<(
        Op<SingleGemmKernel>,
        Op<ElementwiseKernel>,
        Op<SingleGemmKernel>,
    )>,
    resolved: DeepseekV41MegaMoeFfnDpEpWorkletResolved,
}

impl DeepseekV41MegaMoeFfnDpEpWorklet {
    pub fn resolve_config(
        cfg: &DeepseekV41MegaMoeFfnDpEpWorkletConfig,
    ) -> DeepseekV41MegaMoeFfnDpEpWorkletResolved {
        assert!(cfg.ep_size > 0, "ep_size must be positive");
        assert_eq!(
            cfg.num_physical_experts % cfg.ep_size,
            0,
            "physical expert slots must split evenly over the EP ranks"
        );
        assert!(
            cfg.num_physical_experts >= cfg.num_logical_experts.get(),
            "every logical expert needs a physical slot"
        );
        DeepseekV41MegaMoeFfnDpEpWorkletResolved {
            entry: MegaMhcKernelConfig {
                backends: cfg.mhc_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                hidden_size: cfg.hidden_size.clone(),
                hc_mult: cfg.hc_mult,
                hidden_dtype: DType::Bf16,
                sf_layout: SF_LAYOUT_MEGA_MOE.to_string(),
            },
            gate: MegaGateKernelConfig {
                backends: cfg.mega_gate_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                hidden_size: cfg.hidden_size.clone(),
                num_experts: cfg.num_logical_experts.get(),
                num_physical_experts: cfg.num_physical_experts,
                top_k: cfg.top_k,
                scoring_func: cfg.scoring_func.clone(),
                dtype: DType::Bf16,
                max_tokens_per_rank: cfg.max_rank_tokens,
            },
            mega_moe: cfg
                .layer_demands
                .iter()
                .map(|demand| MegaMoeKernelConfig {
                backends: cfg.mega_moe_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                ep_size: cfg.ep_size,
                hidden_size: cfg.hidden_size.clone(),
                intermediate_size: cfg.moe_intermediate_size.clone(),
                num_experts: cfg.num_physical_experts,
                num_shared_experts: cfg.num_shared_experts,
                top_k: cfg.top_k,
                // DeepInfer's `fp8_mlp` + `mxfp4` checkpoint path (mma fp8xfp4).
                activation_dtype: DType::Mxfp8E4m3,
                weight_dtype: DType::Mxfp4E2m1,
                max_tokens_per_rank: cfg.max_rank_tokens,
                expert_demand: demand.clone(),
                placement: cfg.placement,
            })
                .collect(),
            raw_cfg: cfg.clone(),
        }
    }

    pub fn build(
        name: String,
        resolved: DeepseekV41MegaMoeFfnDpEpWorkletResolved,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        macro_rules! op {
            ($kernel:ty, $cfg:expr, $suffix:literal) => {{
                let op_name = format!("{name}.{}", $suffix);
                Op::new(
                    op_name.clone(),
                    Arc::new(<$kernel>::build(op_name, $cfg, bridge)?),
                )
            }};
        }
        let r = resolved.clone();
        Ok(Self {
            entry: match r.raw_cfg.vllm_entry.clone() {
                None => MegaFfnEntry::Mega(op!(MegaMhcKernel, r.entry, "entry.mega_mhc")),
                // The vLLM FFN's own op names.
                Some(vllm) => MegaFfnEntry::Vllm {
                    entry: op!(
                        MhcFusedPostPreRmsNormKernel,
                        vllm.entry,
                        "entry.mega_mhc_post_pre"
                    ),
                    mhc_overlap: MhcOverlapBoundary::build(
                        &format!("{name}.entry"),
                        vllm.mhc_overlap,
                        bridge,
                    )?,
                },
            },
            gate: op!(MegaGateKernel, r.gate, "routed.mega_gate"),
            mega_moe: MegaMoeLayersOp::build(format!("{name}.routed.mega_moe"), &r.mega_moe, bridge)?,
            excess_shared: match &r.raw_cfg.own_token_shared {
                Some(s) => Some((
                    op!(
                        SingleGemmKernel,
                        s.gate_up.clone(),
                        "routed.mega_moe.excess_shared.gate_up"
                    ),
                    op!(
                        ElementwiseKernel,
                        s.act.clone(),
                        "routed.mega_moe.excess_shared.act_and_mul"
                    ),
                    op!(
                        SingleGemmKernel,
                        s.down.clone(),
                        "routed.mega_moe.excess_shared.down"
                    ),
                )),
                None => None,
            },
            name,
            resolved,
        })
    }

    /// One rank's launches before the group kernel.
    pub fn compile_local(&self, b: &mut CostTreeBuilder) -> Vec<CostNode> {
        let mut leaves = match &self.entry {
            MegaFfnEntry::Mega(entry) => vec![entry.compile(b)],
            MegaFfnEntry::Vllm { entry, mhc_overlap } => {
                let mut leaves = vec![entry.compile(b)];
                leaves.extend(mhc_overlap.compile_entry(b));
                leaves
            }
        };
        leaves.push(self.gate.compile(b));
        leaves
    }

    /// The group kernel.
    pub fn compile_exchange(&self, b: &mut CostTreeBuilder) -> CostNode {
        CostNode::Labeled {
            label: format!(
                "{} exchange [DeepGEMM mega MoE over EP{}: dispatch, {} physical expert slots, \
                 fused shared expert, combine; {} rank]",
                self.name,
                self.resolved.raw_cfg.ep_size,
                self.resolved.raw_cfg.num_physical_experts,
                if self.resolved.raw_cfg.price_mean_rank {
                    "mean"
                } else {
                    "busiest"
                }
            ),
            child: Box::new({
                let chain = match &self.excess_shared {
                    Some((gate_up, act, down)) => CostNode::Sum(vec![
                        self.mega_moe.compile(b),
                        gate_up.compile(b),
                        act.compile(b),
                        down.compile(b),
                    ]),
                    None => self.mega_moe.compile(b),
                };
                match &self.entry {
                    MegaFfnEntry::Mega(_) => chain,
                    // vLLM: every rank's side-stream mHC coefficients run
                    // beside the group kernel, as on its NCCL exchange.
                    MegaFfnEntry::Vllm { mhc_overlap, .. } => {
                        let coefficients = CostNode::Max {
                            overlap: 1.0,
                            children: (0..self.resolved.raw_cfg.ep_size)
                                .map(|_| mhc_overlap.compile_beside(Vec::new(), b))
                                .collect(),
                        };
                        CostNode::Parallel {
                            overlap: 1.0,
                            children: vec![chain, coefficients],
                        }
                    }
                }
            }),
        }
    }

    pub fn eval_local(&self, input: &DeepseekV41MoeFfnDpRankInput, ev: &mut Evaluator) {
        let rows = input.num_tokens;
        let zero = rows == 0;
        match &self.entry {
            MegaFfnEntry::Mega(entry) => {
                eval_or_zero(entry, MegaMhcKernelInput { num_tokens: rows }, zero, ev);
            }
            MegaFfnEntry::Vllm { entry, mhc_overlap } => {
                let overlap = !zero && input.mhc_overlap;
                eval_or_zero(
                    entry,
                    MhcRmsNormKernelInput { num_tokens: rows },
                    zero || overlap,
                    ev,
                );
                mhc_overlap.eval_entry(rows, overlap, ev);
            }
        }
        eval_or_zero(
            &self.gate,
            MegaGateKernelInput { num_tokens: rows },
            zero,
            ev,
        );
    }

    pub fn eval_exchange(&self, input: &DeepseekV41MoeFfnDpEpWorkletInput, ev: &mut Evaluator) {
        // DeepInfer: every rank's rows enter the kernel (padding included,
        // routed like any other) and the group waits for the busiest. vLLM:
        // the scheduled rows only, spread over every rank's slots.
        let tokens = group_tokens(&input.ranks, self.resolved.raw_cfg.price_mean_rank);
        let group = MegaMoeKernelInput { num_tokens: tokens };
        if tokens == 0 {
            self.mega_moe.eval_zero(&group, ev);
        } else {
            self.mega_moe.eval(&group, ev);
        }
        if let Some((gate_up, act, down)) = &self.excess_shared {
            let busiest = input
                .ranks
                .iter()
                .map(|rank| rank.scheduled_tokens)
                .max()
                .unwrap_or(0);
            push_excess(
                gate_up,
                |m| SingleGemmKernelInput { m },
                busiest,
                tokens,
                ev,
            );
            push_excess(
                act,
                |num_tokens| ElementwiseKernelInput { num_tokens },
                busiest,
                tokens,
                ev,
            );
            push_excess(down, |m| SingleGemmKernelInput { m }, busiest, tokens, ev);
        }
        if let MegaFfnEntry::Vllm { mhc_overlap, .. } = &self.entry {
            for rank in &input.ranks {
                let live = rank.num_tokens > 0 && rank.mhc_overlap;
                mhc_overlap.eval_side(rank.num_tokens, live, false, ev);
            }
        }
    }
}

/// One leaf holding `k(busiest) - k(priced)`: what the busiest rank's own
/// tokens add over the count the group kernel was priced at (zero when they
/// match).
fn push_excess<K: Probe>(
    op: &Op<K>,
    input: impl Fn(u32) -> K::Input,
    busiest: u32,
    priced: u32,
    ev: &mut Evaluator,
) where
    K::Input: Clone + Into<crate::timing::SlotInput>,
{
    if busiest <= priced {
        eval_or_zero(op, input(priced.max(1)), true, ev);
        return;
    }
    let hi = op.kernel.eval(&input(busiest));
    let lo = if priced == 0 {
        LeafMetrics::ZERO
    } else {
        op.kernel.eval(&input(priced))
    };
    let mut d = hi;
    d.m.time_ms = (hi.m.time_ms - lo.m.time_ms).max(0.0);
    d.m.flops = (hi.m.flops - lo.m.flops).max(0.0);
    d.m.bytes = (hi.m.bytes - lo.m.bytes).max(0.0);
    d.m.energy_j = (hi.m.energy_j - lo.m.energy_j).max(0.0);
    let logged = input(busiest - priced);
    ev.push(d, || logged.into());
}

/// The per-rank token count the group kernel is priced at: the busiest
/// rank's rows, or with `mean` the mean of the scheduled rows (padding is
/// skipped), at least one row when any rank launches.
fn group_tokens(ranks: &[DeepseekV41MoeFfnDpRankInput], mean: bool) -> u32 {
    if !mean {
        return ranks.iter().map(|rank| rank.num_tokens).max().unwrap_or(0);
    }
    let n = ranks.len().max(1) as u64;
    let total: u64 = ranks.iter().map(|rank| rank.scheduled_tokens as u64).sum();
    let launched = ranks.iter().any(|rank| rank.num_tokens > 0);
    (total.div_ceil(n) as u32).max(u32::from(launched))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rank(num_tokens: u32, scheduled_tokens: u32) -> DeepseekV41MoeFfnDpRankInput {
        DeepseekV41MoeFfnDpRankInput {
            num_tokens,
            scheduled_tokens,
            mhc_overlap: false,
        }
    }

    /// Catches vLLM's mega MoE priced at the busiest rank, or with its
    /// padding rows counted.
    #[test]
    fn the_mean_rank_counts_scheduled_rows_and_the_busiest_counts_padded_rows() {
        let ranks = [rank(65536, 65536), rank(1024, 1000), rank(8, 3), rank(8, 0)];
        assert_eq!(group_tokens(&ranks, false), 65536);
        // (65536 + 1000 + 3 + 0) / 4, rounded up.
        assert_eq!(group_tokens(&ranks, true), 16635);
    }

    #[test]
    fn a_dummy_step_launches_one_row_and_an_empty_one_none() {
        assert_eq!(group_tokens(&[rank(1, 0), rank(1, 0)], true), 1);
        assert_eq!(group_tokens(&[rank(0, 0), rank(0, 0)], true), 0);
        assert_eq!(group_tokens(&[], true), 0);
    }

    struct Linear;
    impl Probe for Linear {
        type Input = SingleGemmKernelInput;
        fn kind(&self) -> &'static str {
            "single_gemm"
        }
        fn describe_config(&self) -> serde_json::Value {
            serde_json::Value::Null
        }
        fn eval(&self, input: &SingleGemmKernelInput) -> LeafMetrics {
            let mut m = LeafMetrics::ZERO;
            m.m.time_ms = 0.01 + 0.001 * input.m as f32;
            m
        }
    }

    /// Catches the busiest rank's own shared expert charged in full on top of
    /// the mean (double counting), or not at all.
    #[test]
    fn the_excess_leaf_is_the_busiest_minus_the_priced_count() {
        let op = Op::new("x".into(), Arc::new(Linear));
        let mut buf = [LeafMetrics::ZERO; 2];
        let mut ev = Evaluator::new(&mut buf);
        push_excess(&op, |m| SingleGemmKernelInput { m }, 4000, 1000, &mut ev);
        push_excess(&op, |m| SingleGemmKernelInput { m }, 1000, 1000, &mut ev);
        assert!((buf[0].m.time_ms - 3.0).abs() < 1e-4);
        assert_eq!(buf[1].m.time_ms, 0.0);
    }
}
