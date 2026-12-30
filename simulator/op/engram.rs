//! Engram (conditional memory in an n-gram hash table) → L1 `engram_lookup` (read the block-scaled FP8 table, dequantize) and `engram_gate`
//! (write the values into the residual stream through a gate).

use kernel::bridge::DType;
use kernel::kernels::{EngramLookupKernelConfig, EngramLookupKernelInput, EngramLookupSpec, EngramGateKernelConfig, EngramGateKernelInput, EngramGateSpec};
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, Extent, NewOutput, Tensor};
use crate::SingleKernelOp;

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
    /// Hash columns of the ids when the call also gets other ranks' columns: it writes zeros for those, for an all-reduce after it to fill.
    /// None: the ids are this rank's `local_heads` columns.
    pub hash_heads: Option<u32>,
    /// Most rows of one call in this deployment; None leaves L1's row axis unbounded.
    pub max_rows: Option<u32>,
}

/// Looks up hash ids: one entry of width head_dim per row and hash column, dequantized to bf16. Returns [rows, columns of the ids, head_dim].
/// The table is not a DSL tensor (it is in host memory and takes no GPU memory).
pub fn engram_lookup(name: &str, hash_ids: Tensor, table: &EngramTable) -> Tensor {
    let ids_info = dsl::tensor_info(hash_ids);
    let description = EngramLookup {
        config: EngramLookupKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            local_heads: table.local_heads,
            head_dim: table.head_dim,
            quant_block_size: table.quant_block_size,
            table_rows: table.table_rows,
            residency: table.residency.to_string(),
            weight_dtype: table.weight_dtype,
            hash_heads: table.hash_heads,
            max_tokens_per_rank: table.max_rows,
        },
        row_count_source: ids_info.row_count_source(),
    };
    let shape = vec![ids_info.shape[0].clone(), Extent::Fixed(table.hash_heads.unwrap_or(table.local_heads).into()), Extent::Fixed(table.head_dim.into())];
    dsl::record_op(name, Box::new(description), vec![hash_ids], vec![NewOutput { name: format!("{name}.output"), shape, dtype: DType::Bf16 }], vec![])[0]
}

#[derive(Clone, Debug)]
struct EngramLookup {
    config: EngramLookupKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for EngramLookup {
    type Spec = EngramLookupSpec;

    fn config(&self) -> &EngramLookupKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> EngramLookupKernelInput {
        EngramLookupKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }
    }
}

/// Gated write-back: key_value is a key per residual stream plus one value (the wkv output); computes each stream's gate and adds in place
/// to the residual stream [rows, hc_mult, hidden].
pub fn engram_gate(name: &str, key_value: Tensor, residual_stream: Tensor, max_rows: u32) {
    let stream_info = dsl::tensor_info(residual_stream);
    let [_, hc_mult, hidden] = stream_info.shape.as_slice() else { panic!("{name}: residual stream should be [rows, hc_mult, hidden]") };
    let description = EngramGate {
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

#[derive(Clone, Debug)]
struct EngramGate {
    config: EngramGateKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for EngramGate {
    type Spec = EngramGateSpec;

    fn config(&self) -> &EngramGateKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> EngramGateKernelInput {
        EngramGateKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }
    }
}

