//! Ergo expert-parallel MegaMoE worklet (`ErgoMegaMoeEpWorklet`).
//!
//! Under sequence-parallel residual sharding (`vllm/models/ergo/model.py`
//! `ErgoMoEFeedForward.forward_mega_moe`), layers 1..63 operate directly on
//! each rank's token shard (`T_shard = cdiv(T, tp)`) with NO outer AG/RS:
//!
//! 1. Router GEMM: `gemm_fp32_output` (`M = T_shard, N = 256, K = 8192`, BF16 -> FP32).
//! 2. Router top-k: `moe_fused_topk` (`M = T_shard, E = 256, K = 8`).
//! 3. Fused MegaMoE: `mega_moe_relu2_postnorm` (NVLink EP8 dispatch/combine +
//!    MXFP4 non-gated `relu2` routed experts + replicated BF16 `relu2` shared
//!    expert + per-expert & shared FP32 output RMSNorm).
//! 4. Post-FFN sandwich gated residual RMSNorm (`sandwich_gated_residual_rms_norm`)
//!    on `T_shard` tokens.

use std::sync::Arc;

use crate::op::Op;
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::expert_placement::SlotPlacement;
use crate::timing::kernels::{
    GemmFp32OutputKernel, GemmFp32OutputKernelConfig, GemmFp32OutputKernelInput,
    MegaMoeRelu2PostnormKernel, MegaMoeRelu2PostnormKernelConfig, MegaMoeRelu2PostnormKernelInput,
    MoeFusedTopkKernel, MoeFusedTopkKernelConfig, MoeFusedTopkKernelInput,
    SandwichGatedResidualRmsNormKernel, SandwichGatedResidualRmsNormKernelConfig,
    SandwichGatedResidualRmsNormKernelInput,
};
use crate::timing::result::Probe;
use crate::timing::{
    BuildError, CostNode, CostTreeBuilder, Evaluator, LeafMetrics, PerfApiBridge, SlotInput,
};

#[derive(Clone, Debug)]
pub struct ErgoMegaMoeEpWorkletConfig {
    pub gpu_name: String,
    pub ep_size: u32,
    pub hidden_size: u32,
    pub moe_intermediate_size: u32,
    pub shared_intermediate_size: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub max_tokens_per_rank: u32,
    pub expert_demand: ExpertDemand,
    pub placement: SlotPlacement,
    pub router_backends: Vec<&'static str>,
    pub topk_backends: Vec<&'static str>,
    pub mega_moe_backends: Vec<&'static str>,
    pub sandwich_norm_backends: Vec<&'static str>,
}

#[derive(Clone, Debug)]
pub struct ErgoMegaMoeEpWorkletResolved {
    pub ep_size: u32,
    pub router: GemmFp32OutputKernelConfig,
    pub topk: MoeFusedTopkKernelConfig,
    pub mega_moe: MegaMoeRelu2PostnormKernelConfig,
    pub post_ffn_norm: SandwichGatedResidualRmsNormKernelConfig,
}

#[derive(Clone, Debug, Default)]
pub struct ErgoMegaMoeEpWorkletInput {
    /// Per-rank token shard `T_shard = cdiv(T, tp)`: the rows the router, top-k
    /// and post-FFN norm run on (all `T` rows when the residual is replicated).
    pub shard_tokens: u32,
    /// Rows the expert kernel is priced at, when they differ from
    /// `shard_tokens`. SGLang's all-reduce EP routes every token on every rank
    /// and each rank runs its own experts on them: the same expert work per rank
    /// as EP dispatch of `cdiv(T, ep)` rows, so the kernel is priced there.
    pub expert_tokens: Option<u32>,
}

pub struct ErgoMegaMoeEpWorklet {
    pub name: String,
    ep_size: u32,
    router: Op<GemmFp32OutputKernel>,
    topk: Op<MoeFusedTopkKernel>,
    mega_moe: Op<MegaMoeRelu2PostnormKernel>,
    post_ffn_norm: Op<SandwichGatedResidualRmsNormKernel>,
}

impl ErgoMegaMoeEpWorklet {
    pub fn resolve_config(cfg: &ErgoMegaMoeEpWorkletConfig) -> ErgoMegaMoeEpWorkletResolved {
        assert!(cfg.ep_size >= 1, "ep_size must be >= 1");
        assert!(
            cfg.num_experts % cfg.ep_size == 0,
            "num_experts {} must divide by ep_size {}",
            cfg.num_experts,
            cfg.ep_size
        );
        ErgoMegaMoeEpWorkletResolved {
            ep_size: cfg.ep_size,
            router: GemmFp32OutputKernelConfig {
                backends: cfg.router_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                n: cfg.num_experts.into(),
                k: cfg.hidden_size.into(),
                input_dtype: DType::Bf16,
            },
            topk: MoeFusedTopkKernelConfig {
                backends: cfg.topk_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                num_experts: cfg.num_experts.into(),
                top_k: cfg.top_k,
                dtype: DType::Bf16,
            },
            mega_moe: MegaMoeRelu2PostnormKernelConfig {
                backends: cfg.mega_moe_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                ep_size: cfg.ep_size,
                hidden_size: cfg.hidden_size.into(),
                intermediate_size: cfg.moe_intermediate_size.into(),
                shared_intermediate_size: cfg.shared_intermediate_size.into(),
                num_experts: cfg.num_experts,
                num_shared_experts: 1,
                top_k: cfg.top_k,
                activation_dtype: DType::Mxfp8E4m3,
                weight_dtype: DType::Mxfp4E2m1,
                shared_weight_dtype: DType::Bf16,
                max_tokens_per_rank: cfg.max_tokens_per_rank,
                expert_demand: cfg.expert_demand.clone(),
                placement: cfg.placement.clone(),
            },
            post_ffn_norm: SandwichGatedResidualRmsNormKernelConfig {
                backends: cfg.sandwich_norm_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                hidden: cfg.hidden_size.into(),
                dtype: DType::Bf16,
                residual_dtype: DType::Fp32,
                has_shared: false,
            },
        }
    }

    pub fn build(
        name: String,
        r: ErgoMegaMoeEpWorkletResolved,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        let mk = |slot: &str| format!("{name}.{slot}");
        Ok(Self {
            router: Op::new(
                mk("router"),
                Arc::new(GemmFp32OutputKernel::build(mk("router"), r.router, bridge)?),
            ),
            topk: Op::new(
                mk("topk"),
                Arc::new(MoeFusedTopkKernel::build(mk("topk"), r.topk, bridge)?),
            ),
            mega_moe: Op::new(
                mk("mega_moe"),
                Arc::new(MegaMoeRelu2PostnormKernel::build(
                    mk("mega_moe"),
                    r.mega_moe,
                    bridge,
                )?),
            ),
            post_ffn_norm: Op::new(
                mk("post_ffn_norm"),
                Arc::new(SandwichGatedResidualRmsNormKernel::build(
                    mk("post_ffn_norm"),
                    r.post_ffn_norm,
                    bridge,
                )?),
            ),
            name,
            ep_size: r.ep_size,
        })
    }

    pub fn compile(&self, b: &mut CostTreeBuilder) -> CostNode {
        CostNode::Labeled {
            label: format!(
                "{} (ErgoMegaMoeEpWorklet) [ep={}; relu2_postnorm]",
                self.name, self.ep_size
            ),
            child: Box::new(CostNode::Sum(vec![
                self.router.compile(b),
                self.topk.compile(b),
                self.mega_moe.compile(b),
                self.post_ffn_norm.compile(b),
            ])),
        }
    }

    pub fn eval(&self, input: &ErgoMegaMoeEpWorkletInput, ev: &mut Evaluator) {
        let m = input.shard_tokens;
        let zero = m == 0;
        push(&self.router, GemmFp32OutputKernelInput { m }, zero, ev);
        push(
            &self.topk,
            MoeFusedTopkKernelInput { num_tokens: m },
            zero,
            ev,
        );
        let e = input.expert_tokens.unwrap_or(m);
        push(
            &self.mega_moe,
            MegaMoeRelu2PostnormKernelInput { num_tokens: e },
            zero || e == 0,
            ev,
        );
        push(
            &self.post_ffn_norm,
            SandwichGatedResidualRmsNormKernelInput { m },
            zero,
            ev,
        );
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
