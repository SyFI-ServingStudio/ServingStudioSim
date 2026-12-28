//! MiniMax-M4 dense SwiGLU FFN (layers 0-3) under TP + sequence-parallel
//! residual (`MinimaxM4DenseMlpTpWorklet`); `tp_size == 1` is the DP rank's
//! whole FFN.
//!
//! ```text
//! ag        [tp>1] all-gather T_shard -> T, BF16        (row_all_gather)
//! gate_up   MXFP8 GEMM  T x 2*I/tp x H                   (single_gemm, deepgemm_mxfp8)
//! act       SiLU(gate) * up on I/tp                      (silu_and_mul)
//! down      MXFP8 GEMM  T x H x I/tp                     (single_gemm, deepgemm_mxfp8)
//! rs        [tp>1] reduce-scatter T -> T_shard, BF16     (moe_ep_reduce_scatter)
//! fused_ag  [tp>1] ag + gate_up as one BF16 fused all-gather + GEMM at
//!           T_pad >= fused_ag_min_rows                    (fused_ag_gemm)
//! fused_rs  [tp>1] down + rs as one BF16 GEMM + reduce-scatter at
//!           T_pad >= fused_rs_min_rows                    (cute_gemm_rs)
//! ```
//!
//! The pre-FFN norm is the attention worklet's `post_norm`; the next layer's
//! `in_norm` adds this output to the residual. FP8 activation quantization is
//! taken as fused into the producing kernel.

use std::sync::Arc;

use crate::common::Fabric;
use crate::timing::bridge::DType;
use crate::timing::kernels::moe_ep_all_gather::MoeEpCollectiveKernelInput;
use crate::timing::kernels::{
    CuteGemmRsKernel, CuteGemmRsKernelConfig, CuteGemmRsKernelInput, FusedAgGemmKernel,
    FusedAgGemmKernelConfig, FusedAgGemmKernelInput, MoeEpReduceScatterKernel,
    MoeEpReduceScatterKernelConfig, RowAllGatherKernel, RowAllGatherKernelConfig, SiluAndMulKernel,
    SiluAndMulKernelConfig, SiluAndMulKernelInput, SingleGemmKernel, SingleGemmKernelConfig,
    SingleGemmKernelInput,
};
use crate::timing::result::Probe;
use crate::timing::{
    BuildError, CostNode, CostTreeBuilder, Evaluator, LeafMetrics, PerfApiBridge, SlotInput,
};
use crate::unison::op::compound::Op;

#[derive(Clone, Debug)]
pub struct MinimaxM4DenseMlpTpWorkletConfig {
    pub gpu_name: String,
    pub tp_size: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub max_total_tokens: u32,
    /// Row totals the collectives exchange in equal splits besides their
    /// standard sweep points (a full context-parallel chunk's).
    pub extra_total_tokens: Vec<u32>,
    /// Padded rows from which the fused BF16 all-gather + GEMM competes with
    /// the gather + GEMM (`u32::MAX`: never built).
    pub fused_ag_min_rows: u32,
    /// The same for the fused BF16 GEMM + reduce-scatter.
    pub fused_rs_min_rows: u32,
    pub gemm_backends: Vec<&'static str>,
    /// Element format of the projection GEMMs (MXFP8 for the released M4);
    /// `gemm_backends` must take it.
    pub gemm_dtype: DType,
    pub fused_ag_backends: Vec<&'static str>,
    pub fused_rs_backends: Vec<&'static str>,
    pub act_backends: Vec<&'static str>,
    pub sp_collective_backends: Vec<&'static str>,
}

#[derive(Clone, Debug)]
pub struct MinimaxM4DenseMlpTpWorkletResolved {
    pub tp_size: u32,
    pub inter_per_rank: u32,
    pub fused_ag_min_rows: u32,
    pub fused_rs_min_rows: u32,
    pub ag: Option<RowAllGatherKernelConfig>,
    pub fused_ag: Option<FusedAgGemmKernelConfig>,
    pub fused_rs: Option<CuteGemmRsKernelConfig>,
    pub gate_up: SingleGemmKernelConfig,
    pub act: SiluAndMulKernelConfig,
    pub down: SingleGemmKernelConfig,
    pub rs: Option<MoeEpReduceScatterKernelConfig>,
}

#[derive(Clone, Debug, Default)]
pub struct MinimaxM4DenseMlpTpWorkletInput {
    pub num_tokens: u32,
    pub shard_tokens: u32,
}

pub struct MinimaxM4DenseMlpTpWorklet {
    pub name: String,
    tp_size: u32,
    inter_per_rank: u32,
    gemm_dtype: DType,
    fused_ag_min_rows: u32,
    fused_rs_min_rows: u32,
    ag: Option<Op<RowAllGatherKernel>>,
    fused_ag: Option<Op<FusedAgGemmKernel>>,
    fused_rs: Option<Op<CuteGemmRsKernel>>,
    gate_up: Op<SingleGemmKernel>,
    act: Op<SiluAndMulKernel>,
    down: Op<SingleGemmKernel>,
    rs: Option<Op<MoeEpReduceScatterKernel>>,
}

impl MinimaxM4DenseMlpTpWorklet {
    pub fn resolve_config(
        cfg: &MinimaxM4DenseMlpTpWorkletConfig,
    ) -> MinimaxM4DenseMlpTpWorkletResolved {
        assert!(cfg.tp_size >= 1, "tp_size must be >= 1");
        assert!(
            cfg.intermediate_size % cfg.tp_size == 0,
            "intermediate_size {} must divide by tp_size {}",
            cfg.intermediate_size,
            cfg.tp_size
        );
        let inter = cfg.intermediate_size / cfg.tp_size;
        let has_tp = cfg.tp_size > 1;
        let fp8_gemm = |n: u32, k: u32| SingleGemmKernelConfig {
            backends: cfg.gemm_backends.clone(),
            gpu_name: cfg.gpu_name.clone(),
            n: n.into(),
            k: k.into(),
            dtype: cfg.gemm_dtype,
        };
        MinimaxM4DenseMlpTpWorkletResolved {
            tp_size: cfg.tp_size,
            inter_per_rank: inter,
            fused_ag_min_rows: cfg.fused_ag_min_rows,
            fused_rs_min_rows: cfg.fused_rs_min_rows,
            fused_ag: (has_tp && cfg.fused_ag_min_rows != u32::MAX).then(|| {
                FusedAgGemmKernelConfig {
                    backends: cfg.fused_ag_backends.clone(),
                    gpu_name: cfg.gpu_name.clone(),
                    num_gpus: cfg.tp_size,
                    n: (2 * inter).into(),
                    k: cfg.hidden_size.into(),
                    dtype: DType::Bf16,
                    fabric: Fabric::Nvlink,
                }
            }),
            fused_rs: (has_tp && cfg.fused_rs_min_rows != u32::MAX).then(|| {
                CuteGemmRsKernelConfig {
                    backends: cfg.fused_rs_backends.clone(),
                    gpu_name: cfg.gpu_name.clone(),
                    num_gpus: cfg.tp_size,
                    n: cfg.hidden_size.into(),
                    k: inter.into(),
                    dtype: DType::Bf16,
                    fabric: Fabric::Nvlink,
                }
            }),
            ag: has_tp.then(|| RowAllGatherKernelConfig {
                backends: cfg.sp_collective_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                num_gpus: cfg.tp_size,
                hidden_size: cfg.hidden_size.into(),
                dtype: DType::Bf16,
                fabric: Fabric::Nvlink.as_str().to_string(),
                max_total_tokens: cfg.max_total_tokens,
                extra_total_tokens: cfg.extra_total_tokens.clone(),
            }),
            gate_up: fp8_gemm(2 * inter, cfg.hidden_size),
            act: SiluAndMulKernelConfig {
                backends: cfg.act_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                hidden_dim: inter.into(),
                dtype: DType::Bf16,
            },
            down: fp8_gemm(cfg.hidden_size, inter),
            rs: has_tp.then(|| MoeEpReduceScatterKernelConfig {
                backends: cfg.sp_collective_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                num_gpus: cfg.tp_size,
                hidden_size: cfg.hidden_size.into(),
                dtype: DType::Bf16,
                fabric: Fabric::Nvlink.as_str().to_string(),
                max_total_tokens: cfg.max_total_tokens,
                extra_total_tokens: cfg.extra_total_tokens.clone(),
            }),
        }
    }

    pub fn build(
        name: String,
        r: MinimaxM4DenseMlpTpWorkletResolved,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        let mk = |slot: &str| format!("{name}.{slot}");
        let gemm_dtype = r.gate_up.dtype;
        let ag = match r.ag {
            Some(cfg) => Some(Op::new(
                mk("ag"),
                Arc::new(RowAllGatherKernel::build(mk("ag"), cfg, bridge)?),
            )),
            None => None,
        };
        let rs = match r.rs {
            Some(cfg) => Some(Op::new(
                mk("rs"),
                Arc::new(MoeEpReduceScatterKernel::build(mk("rs"), cfg, bridge)?),
            )),
            None => None,
        };
        let fused_ag = match r.fused_ag {
            Some(cfg) => Some(Op::new(
                mk("fused_ag"),
                Arc::new(FusedAgGemmKernel::build(mk("fused_ag"), cfg, bridge)?),
            )),
            None => None,
        };
        let fused_rs = match r.fused_rs {
            Some(cfg) => Some(Op::new(
                mk("fused_rs"),
                Arc::new(CuteGemmRsKernel::build(mk("fused_rs"), cfg, bridge)?),
            )),
            None => None,
        };
        let gate_up = Op::new(
            mk("gate_up"),
            Arc::new(SingleGemmKernel::build(mk("gate_up"), r.gate_up, bridge)?),
        );
        let act = Op::new(
            mk("silu_and_mul"),
            Arc::new(SiluAndMulKernel::build(mk("silu_and_mul"), r.act, bridge)?),
        );
        let down = Op::new(
            mk("down"),
            Arc::new(SingleGemmKernel::build(mk("down"), r.down, bridge)?),
        );
        Ok(Self {
            name,
            tp_size: r.tp_size,
            inter_per_rank: r.inter_per_rank,
            gemm_dtype,
            fused_ag_min_rows: r.fused_ag_min_rows,
            fused_rs_min_rows: r.fused_rs_min_rows,
            ag,
            fused_ag,
            fused_rs,
            gate_up,
            act,
            down,
            rs,
        })
    }

    pub fn compile(&self, b: &mut CostTreeBuilder) -> CostNode {
        let mut ch = Vec::with_capacity(5);
        if let Some(op) = &self.ag {
            ch.push(op.compile(b));
        }
        ch.push(self.gate_up.compile(b));
        if let Some(op) = &self.fused_ag {
            ch.push(op.compile(b));
        }
        ch.extend([self.act.compile(b), self.down.compile(b)]);
        if let Some(op) = &self.rs {
            ch.push(op.compile(b));
        }
        if let Some(op) = &self.fused_rs {
            ch.push(op.compile(b));
        }
        CostNode::Labeled {
            label: format!(
                "{} (MinimaxM4DenseMlpTpWorklet) [tp={}; SwiGLU {:?}, I/rank {}]",
                self.name, self.tp_size, self.gemm_dtype, self.inter_per_rank
            ),
            child: Box::new(CostNode::Sum(ch)),
        }
    }

    pub fn eval(&self, input: &MinimaxM4DenseMlpTpWorkletInput, ev: &mut Evaluator) {
        let t = input.num_tokens;
        let zero = t == 0;
        let coll = MoeEpCollectiveKernelInput {
            per_rank_tokens: vec![input.shard_tokens; self.tp_size as usize],
        };
        let t_pad = input.shard_tokens * self.tp_size;
        // The fused BF16 path is a candidate from `fused_*_min_rows` rows; the
        // faster of the two paths at this step's shape is charged (per-shape
        // best kernel, as for multi-backend leaves).
        let unfused_ag = if zero {
            0.0
        } else {
            self.ag
                .as_ref()
                .map_or(0.0, |op| op.kernel.eval(&coll).m.time_ms)
                + self
                    .gate_up
                    .kernel
                    .eval(&SingleGemmKernelInput { m: t })
                    .m
                    .time_ms
        };
        let unfused_rs = if zero {
            0.0
        } else {
            self.rs
                .as_ref()
                .map_or(0.0, |op| op.kernel.eval(&coll).m.time_ms)
                + self
                    .down
                    .kernel
                    .eval(&SingleGemmKernelInput { m: t })
                    .m
                    .time_ms
        };
        let use_ag = !zero
            && t_pad >= self.fused_ag_min_rows
            && self.fused_ag.as_ref().is_some_and(|op| {
                op.kernel
                    .eval(&FusedAgGemmKernelInput { m: t_pad })
                    .m
                    .time_ms
                    < unfused_ag
            });
        let use_rs = !zero
            && t_pad >= self.fused_rs_min_rows
            && self.fused_rs.as_ref().is_some_and(|op| {
                op.kernel
                    .eval(&CuteGemmRsKernelInput { m: t_pad })
                    .m
                    .time_ms
                    < unfused_rs
            });
        if let Some(op) = &self.ag {
            push(op, coll.clone(), zero || use_ag, ev);
        }
        push(
            &self.gate_up,
            SingleGemmKernelInput { m: t },
            zero || use_ag,
            ev,
        );
        if let Some(op) = &self.fused_ag {
            push(op, FusedAgGemmKernelInput { m: t_pad }, !use_ag, ev);
        }
        push(&self.act, SiluAndMulKernelInput { num_tokens: t }, zero, ev);
        push(
            &self.down,
            SingleGemmKernelInput { m: t },
            zero || use_rs,
            ev,
        );
        if let Some(op) = &self.rs {
            push(op, coll, zero || use_rs, ev);
        }
        if let Some(op) = &self.fused_rs {
            push(op, CuteGemmRsKernelInput { m: t_pad }, !use_rs, ev);
        }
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
    ev.push(metrics, || input.into());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(tp: u32) -> MinimaxM4DenseMlpTpWorkletConfig {
        MinimaxM4DenseMlpTpWorkletConfig {
            gpu_name: "NVIDIA B300".into(),
            tp_size: tp,
            hidden_size: 7168,
            intermediate_size: 18432,
            max_total_tokens: 8192,
            extra_total_tokens: Vec::new(),
            fused_ag_min_rows: u32::MAX,
            fused_rs_min_rows: u32::MAX,
            gemm_backends: vec!["deepgemm_mxfp8"],
            gemm_dtype: DType::Mxfp8E4m3,
            fused_ag_backends: vec!["vllm_symm_mem"],
            fused_rs_backends: vec!["vllm_cutedsl"],
            act_backends: vec!["vllm_cuda"],
            sp_collective_backends: vec!["mnnvl_lamport"],
        }
    }

    #[test]
    fn tp_splits_the_intermediate_and_tp1_drops_the_collectives() {
        let r = MinimaxM4DenseMlpTpWorklet::resolve_config(&cfg(8));
        assert_eq!(r.gate_up.n, 2 * 2304);
        assert_eq!(r.down.k, 2304);
        assert!(r.ag.is_some() && r.rs.is_some());
        assert!(r.fused_ag.is_none() && r.fused_rs.is_none());
        let r1 = MinimaxM4DenseMlpTpWorklet::resolve_config(&cfg(1));
        assert_eq!(r1.gate_up.n, 2 * 18432);
        assert!(r1.ag.is_none() && r1.rs.is_none());
    }

    #[test]
    #[should_panic(expected = "must divide")]
    fn intermediate_must_divide_by_tp() {
        MinimaxM4DenseMlpTpWorklet::resolve_config(&cfg(7));
    }
}
