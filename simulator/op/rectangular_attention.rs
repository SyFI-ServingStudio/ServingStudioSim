//! Rectangular attention: each request's few query rows over one stretch of KV (block diffusion / DSpark drafts compute a whole
//! query block at once) → L1 `flashinfer_attn_rect`.

use kernel::bridge::DType;
use kernel::kernels::{FlashinferAttnRectKernelConfig, FlashinferAttnRectKernelInput, FlashinferAttnRectSpec};
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, Extent, NewOutput, Tensor};
use crate::SingleKernelOp;
use crate::AttentionHeads;

/// Each request of the current batch has rows_per_request query rows over a KV of length kv_len (the L1 Input has a single length;
/// the deployment passes the mean). The output is [rows, query_heads·head_dim] in query's dtype. Writes zero without requests.
pub fn rectangular_attention(name: &str, query: Tensor, key: Tensor, value: Tensor, rows_per_request: u32, kv_len: RowCountSource, heads: &AttentionHeads) -> Tensor {
    let (query_info, key_info) = (dsl::tensor_info(query), dsl::tensor_info(key));
    let output_width = heads.query_heads.clone() * heads.head_dim.clone();
    assert_eq!(query_info.last_fixed_dimension().get(), output_width.get(), "{name}: {} must be query_heads·head_dim wide", query_info.name);
    let dtype: DType = query_info.dtype;
    let description = RectangularAttention {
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

#[derive(Clone, Debug)]
struct RectangularAttention {
    config: FlashinferAttnRectKernelConfig,
    rows_per_request: u32,
    kv_len: RowCountSource,
}

impl SingleKernelOp for RectangularAttention {
    type Spec = FlashinferAttnRectSpec;

    fn config(&self) -> &FlashinferAttnRectKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> FlashinferAttnRectKernelInput {
        let num_requests = batch.request_count;
        let input = FlashinferAttnRectKernelInput { num_requests, q_len: self.rows_per_request, kv_len: batch.resolve_row_count(self.kv_len) };
        input
    }
    fn launches(&self, batch: &IterationBatch) -> bool {
        batch.request_count > 0
    }
}

