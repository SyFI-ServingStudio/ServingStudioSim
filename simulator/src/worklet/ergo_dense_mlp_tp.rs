//! Ergo Layer-0 dense non-gated ReLU² MLP worklet (`ErgoDenseMlpTpWorklet`).
//!
//! Under sequence-parallel residual sharding (`vllm/models/ergo/model.py`
//! `ErgoReluSquaredFeedForward`), layer 0 wraps its TP-sharded 2-matrix MLP
//! (`up`: `I/tp x H`, `down`: `H x I/tp`) with `row_all_gather` before `up`
//! and `moe_ep_reduce_scatter` after `down` (NOT all-reduce), followed by
//! `sandwich_gated_residual_rms_norm` on `T_shard = cdiv(T, tp)` tokens.

use std::sync::Arc;

use crate::common::Fabric;
use crate::op::Op;
use crate::timing::bridge::DType;
use crate::timing::kernels::moe_ep_all_gather::MoeEpCollectiveKernelInput;
use crate::timing::kernels::{
    ElementwiseKernel, ElementwiseKernelConfig, ElementwiseKernelInput, MoeEpReduceScatterKernel,
    MoeEpReduceScatterKernelConfig, RowAllGatherKernel, RowAllGatherKernelConfig,
    SandwichGatedResidualRmsNormKernel, SandwichGatedResidualRmsNormKernelConfig,
    SandwichGatedResidualRmsNormKernelInput, SingleGemmKernel, SingleGemmKernelConfig,
    SingleGemmKernelInput,
};
use crate::timing::result::Probe;
use crate::timing::{
    BuildError, CostNode, CostTreeBuilder, Evaluator, LeafMetrics, PerfApiBridge, SlotInput,
};

#[derive(Clone, Debug)]
pub struct ErgoDenseMlpTpWorkletConfig {
    pub gpu_name: String,
    pub tp_size: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub max_total_tokens: u32,
    /// See `ErgoAttnTpWorkletConfig::sequence_parallel`; `false` drops the
    /// all-gather / reduce-scatter and the caller charges the all-reduce.
    pub sequence_parallel: bool,
    pub gemm_backends: Vec<&'static str>,
    pub elementwise_backends: Vec<&'static str>,
    pub sp_collective_backends: Vec<&'static str>,
    pub sandwich_norm_backends: Vec<&'static str>,
}

#[derive(Clone, Debug)]
pub struct ErgoDenseMlpTpWorkletResolved {
    pub tp_size: u32,
    pub inter_per_rank: u32,
    pub up_ag: Option<RowAllGatherKernelConfig>,
    pub up_proj: SingleGemmKernelConfig,
    pub relu2: ElementwiseKernelConfig,
    pub down_proj: SingleGemmKernelConfig,
    pub down_rs: Option<MoeEpReduceScatterKernelConfig>,
    pub post_ffn_norm: SandwichGatedResidualRmsNormKernelConfig,
}

#[derive(Clone, Debug, Default)]
pub struct ErgoDenseMlpTpWorkletInput {
    pub num_tokens: u32,
    pub padded_tokens: u32,
    pub shard_tokens: u32,
}

pub struct ErgoDenseMlpTpWorklet {
    pub name: String,
    tp_size: u32,
    up_ag: Option<Op<RowAllGatherKernel>>,
    up_proj: Op<SingleGemmKernel>,
    relu2: Op<ElementwiseKernel>,
    down_proj: Op<SingleGemmKernel>,
    down_rs: Option<Op<MoeEpReduceScatterKernel>>,
    post_ffn_norm: Op<SandwichGatedResidualRmsNormKernel>,
}

impl ErgoDenseMlpTpWorklet {
    pub fn resolve_config(cfg: &ErgoDenseMlpTpWorkletConfig) -> ErgoDenseMlpTpWorkletResolved {
        assert!(cfg.tp_size >= 1, "tp_size must be >= 1");
        assert!(
            cfg.intermediate_size % cfg.tp_size == 0,
            "intermediate_size {} must divide by tp_size {}",
            cfg.intermediate_size,
            cfg.tp_size
        );
        let inter_per_rank = cfg.intermediate_size / cfg.tp_size;
        let bf16_bytes = 2 * inter_per_rank;
        let has_tp = cfg.tp_size > 1 && cfg.sequence_parallel;
        ErgoDenseMlpTpWorkletResolved {
            tp_size: cfg.tp_size,
            inter_per_rank,
            up_ag: has_tp.then(|| RowAllGatherKernelConfig {
                backends: cfg.sp_collective_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                num_gpus: cfg.tp_size,
                hidden_size: cfg.hidden_size.into(),
                dtype: DType::Bf16,
                fabric: Fabric::Nvlink.as_str().to_string(),
                max_total_tokens: cfg.max_total_tokens,
            }),
            up_proj: SingleGemmKernelConfig {
                backends: cfg.gemm_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                n: inter_per_rank.into(),
                k: cfg.hidden_size.into(),
                dtype: DType::Bf16,
            },
            relu2: ElementwiseKernelConfig {
                backends: cfg.elementwise_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                input_bytes_per_token: bf16_bytes.into(),
                output_bytes_per_token: bf16_bytes.into(),
            },
            down_proj: SingleGemmKernelConfig {
                backends: cfg.gemm_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                n: cfg.hidden_size.into(),
                k: inter_per_rank.into(),
                dtype: DType::Bf16,
            },
            down_rs: has_tp.then(|| MoeEpReduceScatterKernelConfig {
                backends: cfg.sp_collective_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                num_gpus: cfg.tp_size,
                hidden_size: cfg.hidden_size.into(),
                dtype: DType::Bf16,
                fabric: Fabric::Nvlink.as_str().to_string(),
                max_total_tokens: cfg.max_total_tokens,
                extra_total_tokens: Vec::new(),
            }),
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
        r: ErgoDenseMlpTpWorkletResolved,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        let mk = |slot: &str| format!("{name}.{slot}");
        let up_ag = match r.up_ag {
            Some(cfg) => Some(Op::new(
                mk("up_ag"),
                Arc::new(RowAllGatherKernel::build(mk("up_ag"), cfg, bridge)?),
            )),
            None => None,
        };
        let down_rs = match r.down_rs {
            Some(cfg) => Some(Op::new(
                mk("down_rs"),
                Arc::new(MoeEpReduceScatterKernel::build(mk("down_rs"), cfg, bridge)?),
            )),
            None => None,
        };
        Ok(Self {
            up_ag,
            up_proj: Op::new(
                mk("up_proj"),
                Arc::new(SingleGemmKernel::build(mk("up_proj"), r.up_proj, bridge)?),
            ),
            relu2: Op::new(
                mk("relu2"),
                Arc::new(ElementwiseKernel::build(mk("relu2"), r.relu2, bridge)?),
            ),
            down_proj: Op::new(
                mk("down_proj"),
                Arc::new(SingleGemmKernel::build(
                    mk("down_proj"),
                    r.down_proj,
                    bridge,
                )?),
            ),
            down_rs,
            post_ffn_norm: Op::new(
                mk("post_ffn_norm"),
                Arc::new(SandwichGatedResidualRmsNormKernel::build(
                    mk("post_ffn_norm"),
                    r.post_ffn_norm,
                    bridge,
                )?),
            ),
            name,
            tp_size: r.tp_size,
        })
    }

    pub fn compile(&self, b: &mut CostTreeBuilder) -> CostNode {
        let mut children = Vec::with_capacity(6);
        if let Some(op) = &self.up_ag {
            children.push(op.compile(b));
        }
        children.extend([
            self.up_proj.compile(b),
            self.relu2.compile(b),
            self.down_proj.compile(b),
        ]);
        if let Some(op) = &self.down_rs {
            children.push(op.compile(b));
        }
        children.push(self.post_ffn_norm.compile(b));
        CostNode::Labeled {
            label: format!(
                "{} (ErgoDenseMlpTpWorklet) [tp={}; relu2]",
                self.name, self.tp_size
            ),
            child: Box::new(CostNode::Sum(children)),
        }
    }

    pub fn eval(&self, input: &ErgoDenseMlpTpWorkletInput, ev: &mut Evaluator) {
        let zero = input.num_tokens == 0;
        let coll = MoeEpCollectiveKernelInput {
            per_rank_tokens: vec![input.shard_tokens; self.tp_size as usize],
        };
        if let Some(op) = &self.up_ag {
            push(op, coll.clone(), zero, ev);
        }
        push(
            &self.up_proj,
            SingleGemmKernelInput {
                m: input.num_tokens,
            },
            zero,
            ev,
        );
        push(
            &self.relu2,
            ElementwiseKernelInput {
                num_tokens: input.num_tokens,
            },
            zero,
            ev,
        );
        push(
            &self.down_proj,
            SingleGemmKernelInput {
                m: input.num_tokens,
            },
            zero,
            ev,
        );
        if let Some(op) = &self.down_rs {
            push(op, coll, zero, ev);
        }
        push(
            &self.post_ffn_norm,
            SandwichGatedResidualRmsNormKernelInput {
                m: input.shard_tokens,
            },
            input.shard_tokens == 0,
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
