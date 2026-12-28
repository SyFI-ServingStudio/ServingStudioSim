//! One physical official verify FFN node per target layer and device role.

mod routing;
pub use crate::unison::model::minimax_m4::official::routing::{OfficialFfnRouting, RouterGeometry};

use std::ops::Range;
use std::sync::Arc;

use crate::timing::bridge::DType;
use crate::timing::kernels::{
    OfficialTargetMoeKernel, OfficialTargetMoeKernelConfig, OfficialTargetMoeKernelInput,
};
use crate::timing::slot_input::OfficialMoeLayersLog;
use crate::timing::{
    BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, LeafMetrics, PerfApiBridge,
};
use crate::unison::op::compound::Op;

pub struct MinimaxM4OfficialFfnConfig {
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub stack: String,
    pub rank_role: String,
    pub hidden_size: Dim,
    pub intermediate_size: Dim,
    pub num_experts: Dim,
    pub top_k: u32,
    pub input_dtype: DType,
    pub dense_weight_format: DType,
    pub routed_weight_format: DType,
    pub dense_depth: usize,
    pub layer_count: usize,
    pub max_batch: u32,
}

pub struct MinimaxM4OfficialFfn {
    layers: Vec<Op<OfficialTargetMoeKernel>>,
}

impl MinimaxM4OfficialFfn {
    pub fn build(
        name: &str,
        cfg: &MinimaxM4OfficialFfnConfig,
        routing: &OfficialFfnRouting,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        let invalid = |e: anyhow::Error| BuildError::FitFailed {
            kind: "official_target_moe",
            reason: e.to_string(),
        };
        if cfg.layer_count <= cfg.dense_depth || cfg.max_batch == 0 {
            return Err(invalid(anyhow::anyhow!(
                "invalid routed depth or batch capacity"
            )));
        }
        let mut built = Vec::new();
        let mut layers = Vec::with_capacity(cfg.layer_count);
        for layer in 0..cfg.layer_count {
            let fmt = if layer < cfg.dense_depth {
                cfg.dense_weight_format
            } else {
                cfg.routed_weight_format
            };
            let tail = layer + 1 == cfg.layer_count;
            let key = (fmt, tail);
            let leaf = format!("{name}.layer_{layer}.official_target_moe");
            let kernel = if let Some((_, kernel)) = built.iter().find(|(k, _)| *k == key) {
                Arc::clone(kernel)
            } else {
                let routing_grid = routing.grid(&cfg.stack, fmt, tail).map_err(invalid)?;
                let resolved = OfficialTargetMoeKernelConfig {
                    backends: cfg.backends.clone(),
                    gpu_name: cfg.gpu_name.clone(),
                    hidden_size: cfg.hidden_size.clone(),
                    intermediate_size: cfg.intermediate_size.clone(),
                    num_experts: cfg.num_experts.clone(),
                    top_k: cfg.top_k,
                    input_dtype: cfg.input_dtype,
                    weight_format: fmt,
                    stack: cfg.stack.clone(),
                    rank_role: cfg.rank_role.clone(),
                    tail,
                    routing_grid,
                };
                let kernel = Arc::new(OfficialTargetMoeKernel::build(
                    leaf.clone(),
                    resolved,
                    bridge,
                )?);
                built.push((key, Arc::clone(&kernel)));
                kernel
            };
            layers.push(Op::new(leaf, kernel));
        }
        Ok(Self { layers })
    }

    /// Mint one representative slot. L4 applies the repeat count after interleaving this slot with IA.
    pub fn compile_layers(&self, layers: Range<u32>, builder: &mut CostTreeBuilder) -> CostNode {
        assert!(!layers.is_empty(), "empty FFN range");
        let first = &self.layers[layers.start as usize];
        assert!(
            self.layers[layers.start as usize..layers.end as usize]
                .iter()
                .all(|op| Arc::ptr_eq(&first.kernel, &op.kernel)),
            "mixed FFN node classes in a repeated slot"
        );
        first.compile(builder)
    }

    /// Each layer performs its own lookup. Scaling the per-layer average by the interval length
    /// reproduces the sum of its physical launches, including different expert unions.
    pub fn eval_layers(
        &self,
        batch_size: u32,
        history_tokens: u32,
        layer_demand: &[u32],
        layers: Range<u32>,
        ev: &mut Evaluator,
    ) {
        let slice = &layer_demand[layers.start as usize..layers.end as usize];
        let kernel = &self.layers[layers.start as usize].kernel;
        let mut sum = LeafMetrics::ZERO;
        for &distinct_experts in slice {
            sum.add_fanin(kernel.eval(&OfficialTargetMoeKernelInput {
                batch_size,
                history_tokens,
                distinct_experts,
            }));
        }
        sum.scale(1.0 / slice.len() as f32);
        ev.push(sum, || {
            OfficialMoeLayersLog {
                batch_size,
                first_layer: layers.start,
                history_tokens,
                distinct_experts_by_layer: slice.to_vec(),
            }
            .into()
        });
    }
}
