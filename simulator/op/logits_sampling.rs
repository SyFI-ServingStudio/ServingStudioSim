//! Sampling from logits: take the k largest of each row, then filter and (when verifying) rejection-sample among those candidates.

use kernel::bridge::DType;
use kernel::kernels::{
    DeepSelectLogitsTopkKernelConfig, DeepSelectLogitsTopkKernelInput, DeepSelectLogitsTopkSpec, FusedSampleKernelConfig,
    FusedSampleKernelInput, FusedSampleSpec,
};
use kernel::Dim;
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, Extent, NewOutput, Tensor};
use crate::SingleKernelOp;

/// Each row's top_k largest logits → `deep_select_logits_topk`. logits: [rows, columns]. Returns scores [rows, top_k] (the IDs
/// are as large).
pub fn select_logits_topk(name: &str, logits: Tensor, top_k: u32, sorted: bool) -> Tensor {
    let info = dsl::tensor_info(logits);
    let description = SelectLogitsTopk {
        config: DeepSelectLogitsTopkKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), num_columns: info.last_fixed_dimension().clone(), top_k, sorted, dtype: info.dtype },
        row_count_source: info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.values"), shape: vec![info.shape[0].clone(), Extent::Fixed(Dim::lit(top_k))], dtype: info.dtype };
    dsl::record_op(name, Box::new(description), vec![logits], vec![output], vec![])[0]
}

#[derive(Clone, Debug)]
struct SelectLogitsTopk {
    config: DeepSelectLogitsTopkKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for SelectLogitsTopk {
    type Spec = DeepSelectLogitsTopkSpec;

    fn config(&self) -> &DeepSelectLogitsTopkKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> DeepSelectLogitsTopkKernelInput {
        DeepSelectLogitsTopkKernelInput { num_rows: batch.resolve_row_count(self.row_count_source) }
    }
}

/// Which filters are on before sampling.
#[derive(Clone, Copy, Debug, Default)]
pub struct SamplingFilters {
    pub top_p: bool,
    pub top_k: bool,
}

/// Softmax, filtering and sampling in one launch → `fused_sample`; with `rejects`, each row also rejection-samples against its
/// draft token. candidates: [rows, candidate count]. Returns one token per row.
pub fn fused_sample(name: &str, candidates: Tensor, filters: SamplingFilters, rejects: bool) -> Tensor {
    let info = dsl::tensor_info(candidates);
    let description = FusedSample {
        config: FusedSampleKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_columns: info.last_fixed_dimension().clone(),
            reject_sampling: rejects,
            top_p_filter: filters.top_p,
            top_k_filter: filters.top_k,
            dtype: info.dtype,
        },
        row_count_source: info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.token_ids"), shape: vec![info.shape[0].clone(), Extent::Fixed(Dim::lit(1))], dtype: DType::Fp32 };
    dsl::record_op(name, Box::new(description), vec![candidates], vec![output], vec![])[0]
}

#[derive(Clone, Debug)]
struct FusedSample {
    config: FusedSampleKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for FusedSample {
    type Spec = FusedSampleSpec;

    fn config(&self) -> &FusedSampleKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> FusedSampleKernelInput {
        FusedSampleKernelInput { num_rows: batch.resolve_row_count(self.row_count_source) }
    }
}

