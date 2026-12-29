//! MXFP4 Marlin MoE in separate launches (vLLM `mxfp4_marlin`): select experts → align into blocks per expert
//! ([`moe_align_block_size`](super::moe_align_block_size)) → fc1 → activation → fc2 → sum each row's top-k outputs.
//! L1: `moe_topk_softplus_sqrt`, `mxfp4_marlin_moe_gemm`, `clamped_swiglu`, `moe_sum`.
//!
//! fc1's output has one row per (row, expert choice): input rows times top_k, which the caller passes as a named row count.

use kernel::bridge::DType;
use kernel::kernels::{
    ClampedSwigluKernelConfig, ClampedSwigluKernelInput, ClampedSwigluSpec,
    MoeSumKernelConfig, MoeSumKernelInput, MoeSumSpec, MoeTopkSoftplusSqrtKernelConfig, MoeTopkSoftplusSqrtKernelInput, MoeTopkSoftplusSqrtSpec,
    Mxfp4MarlinMoeFcRole, Mxfp4MarlinMoeGemmKernelConfig, Mxfp4MarlinMoeGemmKernelInput, Mxfp4MarlinMoeGemmSpec,
};
use kernel::Dim;
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, Extent, NewOutput, Tensor};

use language::math::OpMath;
use crate::SingleKernelOp;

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
    let description = MoeTopkSoftplusSqrt {
        config: MoeTopkSoftplusSqrtKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            selection_mode: if hash_vocab_size.is_some() { "hash" } else { "learned" }.to_string(),
            num_experts: logits_info.last_fixed_dimension().clone(),
            top_k,
            hash_vocab_size: hash_vocab_size.unwrap_or(0),
            logits_dtype: logits_info.dtype,
        },
        row_count_source: logits_info.row_count_source(),
    };
    let output = |local: &str| NewOutput { name: format!("{name}.{local}"), shape: vec![logits_info.shape[0].clone(), Extent::Fixed(Dim::lit(top_k))], dtype: DType::Fp32 };
    let selected = dsl::record_op(name, Box::new(description), vec![logits], vec![output("weights"), output("expert_ids")], vec![]);
    (selected[0], selected[1])
}

#[derive(Clone, Debug)]
struct MoeTopkSoftplusSqrt {
    config: MoeTopkSoftplusSqrtKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for MoeTopkSoftplusSqrt {
    type Spec = MoeTopkSoftplusSqrtSpec;

    fn config(&self) -> &MoeTopkSoftplusSqrtKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> MoeTopkSoftplusSqrtKernelInput {
        MoeTopkSoftplusSqrtKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }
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

fn marlin_gemm(name: &str, fc_role: Mxfp4MarlinMoeFcRole, weight: Tensor, input_width: &Dim, dtype: DType, rows: RowCountSource, experts: &LocalExperts) -> MarlinMoeGemm {
    let weight_info = dsl::tensor_info(weight);
    let [local_experts, n, k] = weight_info.shape.as_slice() else { panic!("{name}: {} must be [experts, n, k]", weight_info.name) };
    assert_eq!(local_experts.fixed().get() as usize, experts.popularity_ppm.len(), "{name}: the weight's expert count differs from the popularity's length");
    assert_eq!(k.fixed(), input_width, "{name}: inner dimensions do not match");
    MarlinMoeGemm {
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
        row_count_source: rows,
    }
}

#[derive(Clone, Debug)]
struct MarlinMoeGemm {
    config: Mxfp4MarlinMoeGemmKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for MarlinMoeGemm {
    type Spec = Mxfp4MarlinMoeGemmSpec;

    fn config(&self) -> &Mxfp4MarlinMoeGemmKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> Mxfp4MarlinMoeGemmKernelInput {
        Mxfp4MarlinMoeGemmKernelInput { num_input_tokens: batch.resolve_row_count(self.row_count_source) }
    }
}

/// Clamped SwiGLU (vLLM `SiluAndMulWithClamp`): silu(clamp(gate, max = limit)) · clamp(up, −limit, limit); gate_up [rows, 2·intermediate],
/// gate first → [rows, intermediate]. limit does not affect the price (None: the model config has none recorded).
pub fn clamped_swiglu(name: &str, gate_up: Tensor, intermediate: Dim, limit: Option<f64>) -> Tensor {
    let info = dsl::tensor_info(gate_up);
    assert_eq!(info.last_fixed_dimension().get(), 2 * intermediate.get(), "{name}: {} must be 2·intermediate wide", info.name);
    let description = ClampedSwiglu {
        config: ClampedSwigluKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), hidden_dim: intermediate.clone(), dtype: info.dtype },
        row_count_source: info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![info.shape[0].clone(), Extent::Fixed(intermediate)], dtype: info.dtype };
    dsl::record_op_with_math(name, Box::new(description), OpMath::ClampedSwiglu { limit }, vec![gate_up], vec![output], vec![])[0]
}

#[derive(Clone, Debug)]
struct ClampedSwiglu {
    config: ClampedSwigluKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for ClampedSwiglu {
    type Spec = ClampedSwigluSpec;

    fn config(&self) -> &ClampedSwigluKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> ClampedSwigluKernelInput {
        ClampedSwigluKernelInput { num_rows: batch.resolve_row_count(self.row_count_source) }
    }
}

/// Weighted sum of each row's top_k outputs: [rows, top_k, hidden] → [rows, hidden].
pub fn sum_expert_outputs(name: &str, expert_outputs: Tensor, weights: Tensor) -> Tensor {
    let info = dsl::tensor_info(expert_outputs);
    let [rows, top_k, hidden] = info.shape.as_slice() else { panic!("{name}: {} must be [rows, top_k, hidden]", info.name) };
    let description = MoeSum {
        config: MoeSumKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), top_k: top_k.fixed().get(), hidden_dim: hidden.fixed().clone(), dtype: info.dtype },
        row_count_source: rows.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![rows.clone(), hidden.clone()], dtype: info.dtype };
    dsl::record_op(name, Box::new(description), vec![expert_outputs, weights], vec![output], vec![])[0]
}

#[derive(Clone, Debug)]
struct MoeSum {
    config: MoeSumKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for MoeSum {
    type Spec = MoeSumSpec;

    fn config(&self) -> &MoeSumKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> MoeSumKernelInput {
        MoeSumKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }
    }
}
