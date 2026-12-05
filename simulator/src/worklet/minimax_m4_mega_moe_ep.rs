//! MiniMax-M4 routed MoE + shared expert as one DeepGEMM MegaMoE EP section
//! (`MinimaxM4MegaMoeEpWorklet`).
//!
//! ```text
//! per rank  gate      DeepGEMM bf16 mega gate: router GEMM (H -> 384), scoring
//!                     (sqrtsoftplus proxy for sigmoid) + bias, top-4  (mega_gate)
//! group     mega_moe  DeepGEMM fp8_fp4_mega_moe: NVLink EP dispatch, MXFP4
//!                     SwiGLU routed experts, fused shared expert, combine
//!                                                                  (mega_moe)
//! ```
//!
//! Both run on each rank's own tokens: under the TP arch the residual shard
//! (`cdiv(T, tp)`, no outer all-gather / reduce-scatter, as Ergo's MegaMoE
//! layers), under the DP arch the rank's whole batch. The MegaMoE kernel
//! synchronizes the EP group, so it is priced at the busiest rank's count and
//! compared with its forced-balance reference ([`MegaMoeBalancedReference`]).
//! `mega_moe` runs clamped SwiGLU and its fused shared expert in the kernel's
//! own format; M4's plain SwiGLU and FP8 shared expert are epilogue / weight
//! format differences inside the same launch (proxy, same work shape).

use std::sync::Arc;

use crate::op::moe::MegaMoeBalancedReference;
use crate::op::Op;
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::expert_placement::SlotPlacement;
use crate::timing::kernels::mega_moe::profiled_ep_size;
use crate::timing::kernels::{
    MegaGateKernel, MegaGateKernelConfig, MegaGateKernelInput, MegaMoeKernel, MegaMoeKernelConfig,
    MegaMoeKernelInput,
};
use crate::timing::result::Probe;
use crate::timing::{
    BuildError, CostNode, CostTreeBuilder, Evaluator, LeafMetrics, PerfApiBridge, SlotInput,
};

#[derive(Clone, Debug)]
pub struct MinimaxM4MegaMoeEpWorkletConfig {
    pub gpu_name: String,
    pub ep_size: u32,
    pub hidden_size: u32,
    pub moe_intermediate_size: u32,
    pub num_experts: u32,
    pub num_shared_experts: u32,
    pub top_k: u32,
    pub scoring_func: String,
    pub max_tokens_per_rank: u32,
    pub expert_demand: ExpertDemand,
    pub placement: SlotPlacement,
    pub gate_backends: Vec<&'static str>,
    pub mega_moe_backends: Vec<&'static str>,
}

#[derive(Clone, Debug)]
pub struct MinimaxM4MegaMoeEpWorkletResolved {
    pub ep_size: u32,
    pub gate: MegaGateKernelConfig,
    pub mega_moe: MegaMoeKernelConfig,
}

#[derive(Clone, Debug, Default)]
pub struct MinimaxM4MegaMoeEpWorkletInput {
    /// Tokens on the busiest EP rank.
    pub rank_tokens: u32,
}

pub struct MinimaxM4MegaMoeEpWorklet {
    pub name: String,
    ep_size: u32,
    gate: Op<MegaGateKernel>,
    mega_moe: Op<MegaMoeKernel>,
    mega_moe_balanced: MegaMoeBalancedReference,
}

impl MinimaxM4MegaMoeEpWorklet {
    pub fn resolve_config(cfg: &MinimaxM4MegaMoeEpWorkletConfig) -> MinimaxM4MegaMoeEpWorkletResolved {
        assert!(cfg.ep_size >= 1, "ep_size must be >= 1");
        assert!(
            cfg.num_experts % cfg.ep_size == 0,
            "num_experts {} must divide by ep_size {}",
            cfg.num_experts,
            cfg.ep_size
        );
        MinimaxM4MegaMoeEpWorkletResolved {
            ep_size: cfg.ep_size,
            gate: MegaGateKernelConfig {
                backends: cfg.gate_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                hidden_size: cfg.hidden_size.into(),
                num_experts: cfg.num_experts,
                num_physical_experts: cfg.num_experts,
                top_k: cfg.top_k,
                scoring_func: cfg.scoring_func.clone(),
                dtype: DType::Bf16,
                max_tokens_per_rank: cfg.max_tokens_per_rank,
            },
            mega_moe: MegaMoeKernelConfig {
                backends: cfg.mega_moe_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                ep_size: cfg.ep_size,
                hidden_size: cfg.hidden_size.into(),
                intermediate_size: cfg.moe_intermediate_size.into(),
                num_experts: cfg.num_experts,
                num_shared_experts: cfg.num_shared_experts,
                top_k: cfg.top_k,
                activation_dtype: DType::Mxfp8E4m3,
                weight_dtype: DType::Mxfp4E2m1,
                max_tokens_per_rank: cfg.max_tokens_per_rank,
                profiled_ep_size: profiled_ep_size(cfg.ep_size),
                expert_demand: cfg.expert_demand.clone(),
                placement: cfg.placement.clone(),
            },
        }
    }

    pub fn build(
        name: String,
        r: MinimaxM4MegaMoeEpWorkletResolved,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        let mk = |slot: &str| format!("{name}.{slot}");
        let gate = Op::new(
            mk("gate"),
            Arc::new(MegaGateKernel::build(mk("gate"), r.gate, bridge)?),
        );
        let mega_moe_balanced =
            MegaMoeBalancedReference::build(&mk("mega_moe"), [&r.mega_moe], bridge)?;
        let mega_moe = Op::new(
            mk("mega_moe"),
            Arc::new(MegaMoeKernel::build(mk("mega_moe"), r.mega_moe, bridge)?),
        );
        Ok(Self {
            name,
            ep_size: r.ep_size,
            gate,
            mega_moe,
            mega_moe_balanced,
        })
    }

    pub fn compile(&self, b: &mut CostTreeBuilder) -> CostNode {
        CostNode::Labeled {
            label: format!(
                "{} (MinimaxM4MegaMoeEpWorklet) [ep={}; mega_gate + mega_moe, shared fused]",
                self.name, self.ep_size
            ),
            child: Box::new(CostNode::Sum(vec![
                self.gate.compile(b),
                self.mega_moe.compile(b),
            ])),
        }
    }

    pub fn eval(&self, input: &MinimaxM4MegaMoeEpWorkletInput, ev: &mut Evaluator) {
        let m = input.rank_tokens;
        let zero = m == 0;
        push(&self.gate, MegaGateKernelInput { num_tokens: m }, zero, ev);
        let input = MegaMoeKernelInput { num_tokens: m };
        let mut metrics = LeafMetrics::ZERO;
        if !zero {
            metrics = self.mega_moe.kernel.eval(&input);
            self.mega_moe_balanced.apply(&mut metrics, &input);
        }
        ev.push(metrics, || input.clone().into());
    }
}

fn push<K>(op: &Op<K>, input: K::Input, zero: bool, ev: &mut Evaluator)
where
    K: Probe,
    K::Input: Clone + Into<SlotInput>,
{
    let metrics = if zero {
        LeafMetrics::ZERO
    } else {
        op.kernel.eval(&input)
    };
    ev.push(metrics, || input.clone().into());
}
