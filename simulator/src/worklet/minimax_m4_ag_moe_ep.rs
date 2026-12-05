//! MiniMax-M4 routed MoE over EP as an all-gather / fused-experts /
//! reduce-scatter exchange (`MinimaxM4AgMoeEpWorklet`), with the shared expert
//! as FP8 GEMMs on each rank's own tokens.
//!
//! The fallback for DeepGEMM's `fp8_fp4_mega_moe`, which cannot instantiate
//! M4's experts: its L2 readiness mask holds 64 L1 N blocks
//! (`scheduler/mega_moe.cuh:147`), and M4's gate/up width 2 x 5120 at
//! BLOCK_N 128 is 80 (B200 fill 26745, every spec). This is the path vLLM
//! runs DeepSeek-V4.1 under DP + EP (`AgRsAll2AllManager`):
//!
//! ```text
//! per rank  gate        DeepGEMM bf16 mega gate (router GEMM, scoring, top-4)  (mega_gate)
//! group     dispatch    MXFP8 hidden + top-k all-gather over the EP group
//!                                                            (moe_ep_quantized_all_gather)
//! group     experts     TRT-LLM MXFP4 fused MoE over every gathered row, its
//!                       48 local experts, precomputed top-k   (nvfp4_fused_moe)
//! group     combine     BF16 reduce-scatter of the expert output (moe_ep_reduce_scatter)
//! per rank  shared      FP8 gate_up, SiLU-and-mul, FP8 down on the rank's tokens
//!                                                            (single_gemm, silu_and_mul)
//! ```
//!
//! At EP1 the norm producer supplies the local MXFP8 input (the same
//! activation boundary as MegaMoE). The experts need no exchange. The
//! shared expert runs serially with the routed work.

use std::sync::Arc;

use crate::common::Fabric;
use crate::op::Op;
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::kernels::moe_ep_all_gather::MoeEpCollectiveKernelInput;
use crate::timing::kernels::{
    MegaGateKernel, MegaGateKernelConfig, MegaGateKernelInput, MoeEpQuantizedAllGatherKernel,
    MoeEpQuantizedAllGatherKernelConfig, MoeEpReduceScatterKernel, MoeEpReduceScatterKernelConfig,
    Nvfp4FusedMoeKernel, Nvfp4FusedMoeKernelConfig, Nvfp4FusedMoeKernelInput, SiluAndMulKernel,
    SiluAndMulKernelConfig, SiluAndMulKernelInput, SingleGemmKernel, SingleGemmKernelConfig,
    SingleGemmKernelInput,
};
use crate::timing::result::Probe;
use crate::timing::{
    BuildError, CostNode, CostTreeBuilder, Evaluator, LeafMetrics, PerfApiBridge, SlotInput,
};

#[derive(Clone, Debug)]
pub struct MinimaxM4AgMoeEpWorkletConfig {
    pub gpu_name: String,
    pub ep_size: u32,
    pub hidden_size: u32,
    pub moe_intermediate_size: u32,
    pub num_experts: u32,
    pub num_shared_experts: u32,
    pub top_k: u32,
    /// The scoring function the mega gate kernel runs (see the arch).
    pub gate_scoring_func: String,
    pub max_tokens_per_rank: u32,
    pub expert_demand: ExpertDemand,
    pub gate_backends: Vec<&'static str>,
    /// MXFP8 dispatch all-gather (`vllm_pynccl`: the Lamport exchange gathers
    /// NVFP4 only) and the BF16 combine reduce-scatter.
    pub dispatch_backends: Vec<&'static str>,
    pub combine_backends: Vec<&'static str>,
    pub moe_backends: Vec<&'static str>,
    pub gemm_backends: Vec<&'static str>,
    pub act_backends: Vec<&'static str>,
}

#[derive(Clone, Debug)]
pub struct MinimaxM4AgMoeEpWorkletResolved {
    pub ep_size: u32,
    pub gate: MegaGateKernelConfig,
    pub dispatch: MoeEpQuantizedAllGatherKernelConfig,
    pub experts: Nvfp4FusedMoeKernelConfig,
    pub combine: MoeEpReduceScatterKernelConfig,
    pub shared_gate_up: SingleGemmKernelConfig,
    pub shared_act: SiluAndMulKernelConfig,
    pub shared_down: SingleGemmKernelConfig,
}

#[derive(Clone, Debug, Default)]
pub struct MinimaxM4AgMoeEpWorkletInput {
    /// Tokens on each EP rank (the residual shard under TP, the rank's batch
    /// under DP), graph-padded.
    pub per_rank_tokens: Vec<u32>,
}

pub struct MinimaxM4AgMoeEpWorklet {
    pub name: String,
    ep_size: u32,
    gate: Op<MegaGateKernel>,
    dispatch: Option<Op<MoeEpQuantizedAllGatherKernel>>,
    experts: Op<Nvfp4FusedMoeKernel>,
    combine: Option<Op<MoeEpReduceScatterKernel>>,
    shared_gate_up: Op<SingleGemmKernel>,
    shared_act: Op<SiluAndMulKernel>,
    shared_down: Op<SingleGemmKernel>,
}

impl MinimaxM4AgMoeEpWorklet {
    pub fn resolve_config(cfg: &MinimaxM4AgMoeEpWorkletConfig) -> MinimaxM4AgMoeEpWorkletResolved {
        assert!(cfg.ep_size >= 1, "ep_size must be >= 1");
        assert!(
            cfg.num_experts % cfg.ep_size == 0,
            "num_experts {} must divide by ep_size {}",
            cfg.num_experts,
            cfg.ep_size
        );
        let g = &cfg.gpu_name;
        let shared_i = cfg.num_shared_experts * cfg.moe_intermediate_size;
        let fp8 = |n: u32, k: u32| SingleGemmKernelConfig {
            backends: cfg.gemm_backends.clone(),
            gpu_name: g.clone(),
            n: n.into(),
            k: k.into(),
            dtype: DType::Fp8E4m3,
        };
        let max_total = cfg.max_tokens_per_rank * cfg.ep_size;
        MinimaxM4AgMoeEpWorkletResolved {
            ep_size: cfg.ep_size,
            gate: MegaGateKernelConfig {
                backends: cfg.gate_backends.clone(),
                gpu_name: g.clone(),
                hidden_size: cfg.hidden_size.into(),
                num_experts: cfg.num_experts,
                num_physical_experts: cfg.num_experts,
                top_k: cfg.top_k,
                scoring_func: cfg.gate_scoring_func.clone(),
                dtype: DType::Bf16,
                max_tokens_per_rank: cfg.max_tokens_per_rank,
            },
            dispatch: MoeEpQuantizedAllGatherKernelConfig {
                backends: cfg.dispatch_backends.clone(),
                gpu_name: g.clone(),
                num_gpus: cfg.ep_size,
                hidden_size: cfg.hidden_size.into(),
                top_k: cfg.top_k.into(),
                activation_dtype: DType::Mxfp8E4m3,
                fabric: Fabric::Nvlink.as_str().to_string(),
                max_total_tokens: max_total,
                extra_total_tokens: Vec::new(),
            },
            experts: Nvfp4FusedMoeKernelConfig {
                backends: cfg.moe_backends.clone(),
                gpu_name: g.clone(),
                hidden_size: cfg.hidden_size.into(),
                intermediate_size: cfg.moe_intermediate_size.into(),
                num_experts: cfg.num_experts.into(),
                num_local_experts: (cfg.num_experts / cfg.ep_size).into(),
                top_k: cfg.top_k,
                input_dtype: DType::Bf16,
                weight_format: DType::Mxfp4E2m1,
                activation_format: None,
                group_size: 32,
                // Finished top-k ids from the gate; the gate applied the routed
                // scale, so the kernel sees 1/1 and no grouping.
                routing_method: "precomputed_dsv4".into(),
                n_group: 1,
                topk_group: 1,
                routed_scaling_numerator: 1,
                routed_scaling_denominator: 1,
                expert_demand: cfg.expert_demand.clone(),
                folded_rank_position: 0,
                extra_token_points: Vec::new(),
                gated_activation: None,
            },
            combine: MoeEpReduceScatterKernelConfig {
                backends: cfg.combine_backends.clone(),
                gpu_name: g.clone(),
                num_gpus: cfg.ep_size,
                hidden_size: cfg.hidden_size.into(),
                dtype: DType::Bf16,
                fabric: Fabric::Nvlink.as_str().to_string(),
                max_total_tokens: max_total,
                extra_total_tokens: Vec::new(),
            },
            shared_gate_up: fp8(2 * shared_i, cfg.hidden_size),
            shared_act: SiluAndMulKernelConfig {
                backends: cfg.act_backends.clone(),
                gpu_name: g.clone(),
                hidden_dim: shared_i.into(),
                dtype: DType::Bf16,
            },
            shared_down: fp8(cfg.hidden_size, shared_i),
        }
    }

    pub fn build(
        name: String,
        r: MinimaxM4AgMoeEpWorkletResolved,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        let mk = |slot: &str| format!("{name}.{slot}");
        let gate = Op::new(mk("gate"), Arc::new(MegaGateKernel::build(mk("gate"), r.gate, bridge)?));
        let dispatch = if r.ep_size > 1 {
            let op = MoeEpQuantizedAllGatherKernel::build(mk("dispatch"), r.dispatch, bridge)?;
            Some(Op::new(mk("dispatch"), Arc::new(op)))
        } else {
            None
        };
        let experts = Op::new(
            mk("experts"),
            Arc::new(Nvfp4FusedMoeKernel::build(mk("experts"), r.experts, bridge)?),
        );
        let combine = if r.ep_size > 1 {
            let op = MoeEpReduceScatterKernel::build(mk("combine"), r.combine, bridge)?;
            Some(Op::new(mk("combine"), Arc::new(op)))
        } else {
            None
        };
        let shared_gate_up = Op::new(
            mk("shared_gate_up"),
            Arc::new(SingleGemmKernel::build(mk("shared_gate_up"), r.shared_gate_up, bridge)?),
        );
        let shared_act = Op::new(
            mk("shared_silu_and_mul"),
            Arc::new(SiluAndMulKernel::build(mk("shared_silu_and_mul"), r.shared_act, bridge)?),
        );
        let shared_down = Op::new(
            mk("shared_down"),
            Arc::new(SingleGemmKernel::build(mk("shared_down"), r.shared_down, bridge)?),
        );
        Ok(Self {
            name,
            ep_size: r.ep_size,
            gate,
            dispatch,
            experts,
            combine,
            shared_gate_up,
            shared_act,
            shared_down,
        })
    }

    pub fn compile(&self, b: &mut CostTreeBuilder) -> CostNode {
        let mut ops = vec![self.gate.compile(b)];
        if let Some(dispatch) = &self.dispatch {
            ops.push(dispatch.compile(b));
        }
        ops.push(self.experts.compile(b));
        if let Some(combine) = &self.combine {
            ops.push(combine.compile(b));
        }
        ops.extend([self.shared_gate_up.compile(b), self.shared_act.compile(b), self.shared_down.compile(b)]);
        CostNode::Labeled {
            label: format!("{} (MinimaxM4AgMoeEpWorklet) [ep={}; TRT-LLM MXFP4 MoE, FP8 shared]", self.name, self.ep_size),
            child: Box::new(CostNode::Sum(ops)),
        }
    }

    pub fn eval(&self, input: &MinimaxM4AgMoeEpWorkletInput, ev: &mut Evaluator) {
        let busiest = input.per_rank_tokens.iter().copied().max().unwrap_or(0);
        let total: u32 = input.per_rank_tokens.iter().sum();
        let zero = total == 0;
        let coll = MoeEpCollectiveKernelInput {
            per_rank_tokens: input.per_rank_tokens.clone(),
        };
        push(&self.gate, MegaGateKernelInput { num_tokens: busiest }, zero, ev);
        if let Some(op) = &self.dispatch { push(op, coll.clone(), zero, ev); }
        push(&self.experts, Nvfp4FusedMoeKernelInput { num_tokens: total }, zero, ev);
        if let Some(op) = &self.combine { push(op, coll, zero, ev); }
        push(&self.shared_gate_up, SingleGemmKernelInput { m: busiest }, zero, ev);
        push(&self.shared_act, SiluAndMulKernelInput { num_tokens: busiest }, zero, ev);
        push(&self.shared_down, SingleGemmKernelInput { m: busiest }, zero, ev);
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
