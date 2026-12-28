//! Vocabulary-parallel verify head and the device-side input/retirement launches in MSA.

use crate::timing::kernels::{
    official_target_attention::TP7_BATCH_SEGMENTS, OfficialVerifyHeadKernel,
    OfficialVerifyHeadKernelConfig, OfficialVerifyHeadKernelInput,
};
use crate::timing::{BuildError, CostNode, CostTreeBuilder, Evaluator, LeafMetrics, PerfApiBridge};
use crate::unison::op::compound::batch_dispatch::BatchDispatch;
use crate::unison::op::compound::Op;
use std::sync::Arc;

pub struct OfficialVerifyHeadTpConfig<'a> {
    pub stack: &'a str,
    pub gpu: &'a str,
    pub backends: &'a [&'static str],
    pub rank: u32,
    pub max_requests: u32,
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub verify_width: u32,
}

struct Launch {
    min_batch: u32,
    op: BatchDispatch<OfficialVerifyHeadKernel>,
}

pub struct VerifyLaunches(Vec<Launch>);

impl VerifyLaunches {
    pub fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        CostNode::Sum(
            self.0
                .iter()
                .map(|launch| launch.op.compile(builder))
                .collect(),
        )
    }

    pub fn eval(&self, batch_size: u32, ev: &mut Evaluator) {
        let shape = OfficialVerifyHeadKernelInput { batch_size };
        for launch in &self.0 {
            if batch_size < launch.min_batch {
                ev.push(LeafMetrics::ZERO, || shape.clone().into());
            } else {
                launch.op.eval(batch_size, &shape, ev);
            }
        }
    }
}

pub struct OfficialVerifyHeadTpWorklet {
    pub target_input: VerifyLaunches,
    pub verify: VerifyLaunches,
}

impl OfficialVerifyHeadTpWorklet {
    pub fn build(
        name: &str,
        cfg: &OfficialVerifyHeadTpConfig,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        let build = |role: &str, first_batch: u32| -> Result<Launch, BuildError> {
            let path = format!("{name}.{role}.official_verify_head");
            let mut variants = Vec::new();
            for &(lo, end) in &TP7_BATCH_SEGMENTS {
                if lo < first_batch || lo > cfg.max_requests {
                    continue;
                }
                let hi = end.min(cfg.max_requests);
                let operation = if role == "score" {
                    if lo == 1 {
                        "head_persistent"
                    } else {
                        "head_gemm"
                    }
                } else {
                    role
                };
                let config = OfficialVerifyHeadKernelConfig {
                    backends: cfg.backends.to_vec(),
                    gpu_name: cfg.gpu.to_owned(),
                    stack: cfg.stack.to_owned(),
                    rank: cfg.rank,
                    operation: operation.to_owned(),
                    min_batch_size: lo,
                    max_batch_size: hi,
                    graph_capacity: hi,
                    hidden_size: cfg.hidden_size,
                    vocab_size: cfg.vocab_size,
                    verify_width: cfg.verify_width,
                };
                let variant = format!("{path}.b{lo}_{hi}");
                let kernel = OfficialVerifyHeadKernel::build(variant.clone(), config, bridge)?;
                variants.push((lo, hi, Op::new(variant, Arc::new(kernel))));
            }
            Ok(Launch {
                min_batch: first_batch,
                op: BatchDispatch::new(path, variants),
            })
        };
        let single = cfg.stack == "dcp8";
        let mut prefix = Vec::new();
        if single {
            prefix.push(build("inject_acceptance", 1)?);
            prefix.push(build("embedding_gather", 1)?);
        } else {
            if cfg.max_requests > 1 {
                prefix.push(build("gather_tokens", 2)?);
            }
            prefix.push(build("gather_embeddings", 1)?);
        }
        let mut finish = vec![
            build("head_norm", 1)?,
            build("score", 1)?,
            build("head_finish_pdl", 1)?,
        ];
        if single {
            finish.push(build("advance_emit_next_anchor", 1)?);
        }
        Ok(Self {
            target_input: VerifyLaunches(prefix),
            verify: VerifyLaunches(finish),
        })
    }
}
