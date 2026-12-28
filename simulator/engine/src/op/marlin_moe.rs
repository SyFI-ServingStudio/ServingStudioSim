//! MXFP4 Marlin MoE in separate launches (vLLM `mxfp4_marlin`): select experts → align into blocks per expert
//! ([`moe_align_block_size`](super::moe_align_block_size)) → fc1 → activation → fc2 → sum each row's top-k outputs.
//! L1: `moe_topk_softplus_sqrt`, `mxfp4_marlin_moe_gemm`, `clamped_swiglu`, `moe_sum`.
//!
//! fc1's output has one row per (row, expert choice): input rows times top_k, which the caller passes as a named row count.

use crate::timing::bridge::DType;
use crate::timing::kernels::{
    ClampedSwigluKernelConfig, ClampedSwigluKernelInput, ClampedSwigluSpec,
    MoeSumKernelConfig, MoeSumKernelInput, MoeSumSpec, MoeTopkSoftplusSqrtKernelConfig, MoeTopkSoftplusSqrtKernelInput, MoeTopkSoftplusSqrtSpec,
    Mxfp4MarlinMoeFcRole, Mxfp4MarlinMoeGemmKernelConfig, Mxfp4MarlinMoeGemmKernelInput, Mxfp4MarlinMoeGemmSpec,
};
use crate::timing::Dim;
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};

use super::math::OpMath;
use super::single_launch::{LaunchRule, Rows, SingleLaunch};

/// The experts one rank holds: each expert's popularity (ppm, one entry per expert) and how many experts a row selects.
#[derive(Clone, Debug)]
pub struct LocalExperts {
    pub popularity_ppm: Vec<u32>,
    pub top_k: u32,
}

/// top_k experts per row, scored sqrt(softplus(logits)); with hash_vocab_size a table maps token ID to experts and logits only give
/// weights. logits [rows, experts] fp32. Returns (weights, expert IDs), each [rows, top_k] (int32 IDs, held as Fp32 for their 4 bytes).
pub fn sqrt_softplus_topk(name: &str, logits: Tensor, top_k: u32, hash_vocab_size: Option<u32>) -> (Tensor, Tensor) {
    let logits_info = dsl::tensor_info(logits);
    let description = SingleLaunch::<MoeTopkSoftplusSqrtSpec, _> {
        config: MoeTopkSoftplusSqrtKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            selection_mode: if hash_vocab_size.is_some() { "hash" } else { "learned" }.to_string(),
            num_experts: logits_info.last_fixed_dimension().clone(),
            top_k,
            hash_vocab_size: hash_vocab_size.unwrap_or(0),
            logits_dtype: logits_info.dtype,
        },
        rule: Rows(logits_info.row_count_source()),
    };
    let output = |local: &str| NewOutput { name: format!("{name}.{local}"), shape: vec![logits_info.shape[0].clone(), Extent::Fixed(Dim::lit(top_k))], dtype: DType::Fp32 };
    let selected = dsl::record_op(name, Box::new(description), vec![logits], vec![output("weights"), output("expert_ids")], vec![]);
    (selected[0], selected[1])
}

impl LaunchRule<MoeTopkSoftplusSqrtSpec> for Rows {
    fn launch(&self, _: &MoeTopkSoftplusSqrtKernelConfig, batch: &IterationBatch) -> (MoeTopkSoftplusSqrtKernelInput, bool) {
        (MoeTopkSoftplusSqrtKernelInput { num_tokens: batch.resolve_row_count(self.0) }, true)
    }
}

/// fc1: sends each gathered row [rows, hidden] to the local experts it selected; weight [experts, 2·intermediate, hidden].
/// The output has one row per (row, expert choice): [routed_rows, 2·intermediate].
pub fn marlin_expert_fc1(name: &str, input: Tensor, blocks: Tensor, weight: Tensor, routed_rows: RowCountSource, experts: &LocalExperts) -> Tensor {
    let output = vec![Extent::BatchRows(routed_rows), dsl::tensor_info(weight).shape[1].clone()];
    let info = dsl::tensor_info(input);
    let description = marlin_gemm(name, Mxfp4MarlinMoeFcRole::Fc1, weight, info.last_fixed_dimension(), info.dtype, info.row_count_source(), experts);
    dsl::record_op(name, Box::new(description), vec![input, blocks, weight], vec![NewOutput { name: format!("{name}.output"), shape: output, dtype: info.dtype }], vec![])[0]
}

/// fc2: multiplies the activated [routed_rows, intermediate] by weight [experts, hidden, intermediate] into output [rows, top_k,
/// hidden], which the caller has zeroed (positions of other ranks' experts stay zero).
pub fn marlin_expert_fc2(name: &str, activated: Tensor, blocks: Tensor, weight: Tensor, output: Tensor, experts: &LocalExperts) {
    let info = dsl::tensor_info(activated);
    let rows = dsl::tensor_info(output).row_count_source();
    let description = marlin_gemm(name, Mxfp4MarlinMoeFcRole::Fc2, weight, info.last_fixed_dimension(), info.dtype, rows, experts);
    dsl::record_op(name, Box::new(description), vec![activated, blocks, weight], vec![], vec![output]);
}

fn marlin_gemm(name: &str, fc_role: Mxfp4MarlinMoeFcRole, weight: Tensor, input_width: &Dim, dtype: DType, rows: RowCountSource, experts: &LocalExperts) -> SingleLaunch<Mxfp4MarlinMoeGemmSpec, Rows> {
    let weight_info = dsl::tensor_info(weight);
    let [local_experts, n, k] = weight_info.shape.as_slice() else { panic!("{name}: {} must be [experts, n, k]", weight_info.name) };
    assert_eq!(local_experts.fixed().get() as usize, experts.popularity_ppm.len(), "{name}: the weight's expert count differs from the popularity's length");
    assert_eq!(k.fixed(), input_width, "{name}: inner dimensions do not match");
    SingleLaunch {
        config: Mxfp4MarlinMoeGemmKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            fc_role,
            n: n.fixed().clone(),
            k: k.fixed().clone(),
            dtype,
            routing_top_k: experts.top_k,
            local_ppm: experts.popularity_ppm.clone(),
        },
        rule: Rows(rows),
    }
}

impl LaunchRule<Mxfp4MarlinMoeGemmSpec> for Rows {
    fn launch(&self, _: &Mxfp4MarlinMoeGemmKernelConfig, batch: &IterationBatch) -> (Mxfp4MarlinMoeGemmKernelInput, bool) {
        (Mxfp4MarlinMoeGemmKernelInput { num_input_tokens: batch.resolve_row_count(self.0) }, true)
    }
}

/// Clamped SwiGLU: gate_up [rows, 2·intermediate] → [rows, intermediate].
pub fn clamped_swiglu(name: &str, gate_up: Tensor, intermediate: Dim, limit: Option<f64>) -> Tensor {
    let info = dsl::tensor_info(gate_up);
    assert_eq!(info.last_fixed_dimension().get(), 2 * intermediate.get(), "{name}: {} must be 2·intermediate wide", info.name);
    let description = SingleLaunch::<ClampedSwigluSpec, _> {
        config: ClampedSwigluKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), hidden_dim: intermediate.clone(), dtype: info.dtype },
        rule: Rows(info.row_count_source()),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![info.shape[0].clone(), Extent::Fixed(intermediate)], dtype: info.dtype };
    dsl::record_op_with_math(name, Box::new(description), OpMath::ClampedSwiglu { limit }, vec![gate_up], vec![output], vec![])[0]
}

impl LaunchRule<ClampedSwigluSpec> for Rows {
    fn launch(&self, _: &ClampedSwigluKernelConfig, batch: &IterationBatch) -> (ClampedSwigluKernelInput, bool) {
        (ClampedSwigluKernelInput { num_rows: batch.resolve_row_count(self.0) }, true)
    }
}

/// Weighted sum of each row's top_k outputs: [rows, top_k, hidden] → [rows, hidden].
pub fn sum_expert_outputs(name: &str, expert_outputs: Tensor, weights: Tensor) -> Tensor {
    let info = dsl::tensor_info(expert_outputs);
    let [rows, top_k, hidden] = info.shape.as_slice() else { panic!("{name}: {} must be [rows, top_k, hidden]", info.name) };
    let description = SingleLaunch::<MoeSumSpec, _> {
        config: MoeSumKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), top_k: top_k.fixed().get(), hidden_dim: hidden.fixed().clone(), dtype: info.dtype },
        rule: Rows(rows.row_count_source()),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![rows.clone(), hidden.clone()], dtype: info.dtype };
    dsl::record_op(name, Box::new(description), vec![expert_outputs, weights], vec![output], vec![])[0]
}

impl LaunchRule<MoeSumSpec> for Rows {
    fn launch(&self, _: &MoeSumKernelConfig, batch: &IterationBatch) -> (MoeSumKernelInput, bool) {
        (MoeSumKernelInput { num_tokens: batch.resolve_row_count(self.0) }, true)
    }
}
