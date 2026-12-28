//! Rectangular attention: each request's few query rows over one stretch of KV (block diffusion / DSpark drafts compute a whole
//! query block at once) → L1 `flashinfer_attn_rect`.

use crate::timing::bridge::DType;
use crate::timing::kernels::{FlashinferAttnRectKernel, FlashinferAttnRectKernelConfig, FlashinferAttnRectKernelInput, FlashinferAttnRectSpec};
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Evaluator, KernelConfig, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription};
use crate::unison::op::AttentionHeads;

/// Each request of the current batch has rows_per_request query rows over a KV of length kv_len (the L1 Input has a single length;
/// the deployment passes the mean). The output is [rows, query_heads·head_dim] in query's dtype. Writes zero without requests.
pub fn rectangular_attention(name: &str, query: Tensor, key: Tensor, value: Tensor, rows_per_request: u32, kv_len: RowCountSource, heads: &AttentionHeads) -> Tensor {
    let (query_info, key_info) = (dsl::tensor_info(query), dsl::tensor_info(key));
    let output_width = heads.query_heads.clone() * heads.head_dim.clone();
    assert_eq!(query_info.last_fixed_dimension().get(), output_width.get(), "{name}: {} must be query_heads·head_dim wide", query_info.name);
    let dtype: DType = query_info.dtype;
    let description = RectangularAttentionOpDescription {
        config: FlashinferAttnRectKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_qo_heads: heads.query_heads.clone(),
            num_kv_heads: heads.kv_heads.clone(),
            head_dim: heads.head_dim.clone(),
            q_dtype: dtype,
            kv_dtype: key_info.dtype,
            o_dtype: dtype,
        },
        rows_per_request,
        kv_len,
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![query_info.shape[0].clone(), Extent::Fixed(output_width)], dtype };
    dsl::record_op(name, Box::new(description), vec![query, key, value], vec![output], vec![])[0]
}

struct RectangularAttentionOpDescription {
    config: FlashinferAttnRectKernelConfig,
    rows_per_request: u32,
    kv_len: RowCountSource,
}

impl OpDescription for RectangularAttentionOpDescription {
    fn fold_key(&self) -> String {
        format!("flashinfer_attn_rect {:?} rows_per_request={:?} kv_len={:?}", self.config, self.rows_per_request, self.kv_len)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<FlashinferAttnRectSpec>(call_name, config.compute_dtype())?;
        let kernel = FlashinferAttnRectKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltRectangularAttentionOp { name, kernel, rows_per_request: self.rows_per_request, kv_len: self.kv_len }))
    }
}

struct BuiltRectangularAttentionOp {
    name: String,
    kernel: FlashinferAttnRectKernel,
    rows_per_request: u32,
    kv_len: RowCountSource,
}

impl BuiltOp for BuiltRectangularAttentionOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let num_requests = batch.request_count;
        let input = FlashinferAttnRectKernelInput { num_requests, q_len: self.rows_per_request, kv_len: batch.resolve_row_count(self.kv_len) };
        eval_atomic_op(&self.kernel, input, active && num_requests > 0, evaluator);
    }
}
