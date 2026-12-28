//! Engram (conditional memory in an n-gram hash table) → L1 `engram_lookup` (read the block-scaled FP8 table, dequantize) and `engram_gate`
//! (write the values into the residual stream through a gate).

use crate::timing::bridge::DType;
use crate::timing::kernels::{EngramLookupKernel, EngramLookupKernelConfig, EngramLookupKernelInput, EngramLookupSpec, EngramGateKernel, EngramGateKernelConfig, EngramGateKernelInput, EngramGateSpec};
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Evaluator, KernelConfig, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription};

/// This rank's shard of one Engram table.
#[derive(Clone, Debug)]
pub struct EngramTable {
    pub local_heads: u32,
    pub head_dim: u32,
    pub quant_block_size: u32,
    pub table_rows: u64,
    /// Where the table lives (L1's `residency`, e.g. host_uva).
    pub residency: &'static str,
    pub weight_dtype: DType,
}

/// Looks up hash ids: local_heads entries of width head_dim per row, dequantized to bf16. Returns [rows, local_heads, head_dim].
/// The table is not a DSL tensor (it is in host memory and takes no GPU memory).
pub fn engram_lookup(name: &str, hash_ids: Tensor, table: &EngramTable) -> Tensor {
    let ids_info = dsl::tensor_info(hash_ids);
    let description = EngramLookupOpDescription {
        config: EngramLookupKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            local_heads: table.local_heads,
            head_dim: table.head_dim,
            quant_block_size: table.quant_block_size,
            table_rows: table.table_rows,
            residency: table.residency.to_string(),
            weight_dtype: table.weight_dtype,
        },
        row_count_source: ids_info.row_count_source(),
    };
    let shape = vec![ids_info.shape[0].clone(), Extent::Fixed(table.local_heads.into()), Extent::Fixed(table.head_dim.into())];
    dsl::record_op(name, Box::new(description), vec![hash_ids], vec![NewOutput { name: format!("{name}.output"), shape, dtype: DType::Bf16 }], vec![])[0]
}

struct EngramLookupOpDescription {
    config: EngramLookupKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for EngramLookupOpDescription {
    fn fold_key(&self) -> String {
        format!("engram_lookup {:?} rows={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<EngramLookupSpec>(call_name, config.compute_dtype())?;
        let kernel = EngramLookupKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltEngramLookupOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltEngramLookupOp {
    name: String,
    kernel: EngramLookupKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltEngramLookupOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, EngramLookupKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

/// Gated write-back: key_value is a key per residual stream plus one value (the wkv output); computes each stream's gate and adds in place
/// to the residual stream [rows, hc_mult, hidden].
pub fn engram_gate(name: &str, key_value: Tensor, residual_stream: Tensor, max_rows: u32) {
    let stream_info = dsl::tensor_info(residual_stream);
    let [_, hc_mult, hidden] = stream_info.shape.as_slice() else { panic!("{name}: residual stream should be [rows, hc_mult, hidden]") };
    let description = EngramGateOpDescription {
        config: EngramGateKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            hc_mult: hc_mult.fixed().get(),
            hidden_size: hidden.fixed().clone(),
            dtype: stream_info.dtype,
            max_tokens_per_rank: max_rows,
        },
        row_count_source: stream_info.row_count_source(),
    };
    dsl::record_op(name, Box::new(description), vec![key_value, residual_stream], vec![], vec![residual_stream]);
}

struct EngramGateOpDescription {
    config: EngramGateKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for EngramGateOpDescription {
    fn fold_key(&self) -> String {
        format!("engram_gate {:?} rows={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<EngramGateSpec>(call_name, config.compute_dtype())?;
        let kernel = EngramGateKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltEngramGateOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltEngramGateOp {
    name: String,
    kernel: EngramGateKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltEngramGateOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, EngramGateKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}
