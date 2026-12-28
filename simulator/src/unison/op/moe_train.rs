//! Op signatures for MoE training (EP): dispatch / combine → L1 `moe_alltoall`; expert GEMMs → L1 `grouped_gemm` (forward and
//! dgrad); expert weight gradients → L1 `grouped_gemm_wgrad`.
//!
//! Rows: with uniform routing and balanced EP ranks, a rank is expected to receive local tokens × top_k expert rows (token,
//! expert). Activations on the expert side are therefore [Tokens, top_k, width]: the row count is still each iteration's
//! `RowCountSource::Tokens`, and the bytes are those of the real expert rows.
//!
//! The all-to-all's backend is a placeholder. The real one should be hierarchical and deduplicated by node like DeepEP internode
//! (RDMA to the target node, then NVLink forwarding inside it); `moe_alltoall` is FlashInfer MNNVL's single-level all-to-all, and
//! a cross-node curve still has to be measured.

use crate::timing::bridge::DType;
use crate::timing::kernels::moe_alltoall::MoeAlltoallDirection;
use crate::timing::kernels::{
    GroupedGemmKernelConfig, GroupedGemmWgradKernel, GroupedGemmWgradKernelConfig,
    GroupedGemmWgradKernelInput, GroupedGemmWgradSpec,
};
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::grouped_gemm::GroupedGemmOpDescription;
use crate::unison::op::moe_alltoall::{ExpertAlltoall, MoeAlltoallOpDescription, WireRows};
use crate::unison::op::{eval_atomic_op, BuiltOp, CommunicationGroup, OpDescription};

/// The EP deployment for training: the EP group, the routing rule, and the load distribution of this rank's local experts.
#[derive(Clone, Debug)]
pub struct ExpertParallelTraining {
    pub group: CommunicationGroup,
    pub num_experts: u32,
    pub top_k: u32,
    /// ppm of each of this rank's num_experts / ep_size experts (each 1e6 / num_experts with uniform routing).
    pub local_ppm: Vec<u32>,
}

impl ExpertParallelTraining {
    /// How many distinct EP ranks a token goes to on average (top_k experts drawn without replacement from num_experts; each rank
    /// has num_experts / ep_size).
    pub fn destinations_per_token(&self) -> f64 {
        let (rank_count, num_experts) = (self.group.rank_count, self.num_experts);
        // Same formula as `_destinations_per_token` in `profiling/runners/moe/flashinfer_mnnvl_alltoall.py`.
        let experts_elsewhere = i64::from(num_experts - num_experts / rank_count);
        let mut miss = 1.0_f64;
        for pick in 0..self.top_k {
            let remaining = experts_elsewhere - i64::from(pick);
            if remaining <= 0 {
                return f64::from(rank_count);
            }
            miss *= remaining as f64 / f64::from(num_experts - pick);
        }
        f64::from(rank_count) * (1.0 - miss)
    }

    /// Rows on the wire in one all-to-all: one per (token, distinct target rank). When balanced, the busiest sender and receiver are equal.
    pub fn wire_rows(&self, tokens: u32) -> u32 {
        (f64::from(tokens) * self.destinations_per_token()).round() as u32
    }

    /// The grouped GEMM's Input: all tokens in the EP group × top_k (every rank has the same local token count).
    fn global_expert_selections(&self, tokens: u32) -> u32 {
        tokens * self.top_k * self.group.rank_count
    }
}

// ───────────────────────── dispatch / combine ─────────────────────────

/// EP's all-to-all. input's first dimension is the local tokens (`RowCountSource::Tokens`); a message row is input's last
/// dimension × bf16. Rows on the wire = local tokens × distinct target ranks per token ([`ExpertParallelTraining::wire_rows`]),
/// the same for sending and receiving. routing is the top-k weights and indices (dispatch uses the indices, combine the weights,
/// fused in the kernel). The output is output_shape.
///
/// - `Dispatch`: local tokens [Tokens, hidden] → expert side [Tokens, top_k, hidden] (rows ordered by expert, expanded in the
///   kernel); combine's backward also has this direction (output gradients go to the experts).
/// - `Combine`: expert outputs [Tokens, top_k, hidden] → local [Tokens, hidden] (each target rank first reduces its experts'
///   weighted sum to one row and sends it back; the receiver adds these rows); dispatch's backward also has this direction.
pub fn moe_alltoall(name: &str, input: Tensor, routing: Tensor, output_shape: Vec<Extent>, direction: MoeAlltoallDirection,
    expert_parallel: &ExpertParallelTraining) -> Tensor {
    let input_info = dsl::tensor_info(input);
    let hidden = input_info.last_fixed_dimension().clone();
    let exchange = ExpertAlltoall {
        ep_size: expert_parallel.group.rank_count,
        experts_per_token: expert_parallel.top_k,
        num_experts: expert_parallel.num_experts,
        fabric: expert_parallel.group.fabric,
    };
    let op_description = MoeAlltoallOpDescription::new(&exchange, hidden * DType::Bf16.size_bytes(), direction, Some(TRAINING_MAX_ALLTOALL_ROWS),
        WireRows::Balanced { local_rows: input_info.row_count_source(), destinations_per_token: expert_parallel.destinations_per_token() });
    let output = NewOutput { name: format!("{name}.output"), shape: output_shape, dtype: input_info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![input, routing], vec![output], vec![])[0]
}

// ───────────────────────── Expert GEMM ─────────────────────────

/// The upper bound of `global_expert_selections` for the training expert GEMMs (`grouped_gemm`, forward and dgrad). A micro-batch
/// has hundreds of thousands to millions of assignments in the EP group (2^21 for 128k, CP8, EP16; 2^22 for 256k), so it goes to
/// 2^23, as `grouped_gemm_wgrad`'s grid does.
const TRAINING_MAX_GLOBAL_EXPERT_SELECTIONS: u32 = 1 << 23;

/// Upper bound of moe_alltoall's row axis in training: a 128k sequence puts 86–107 thousand rows per rank on the wire and 256k
/// doubles it to about 214 thousand; 2^18 leaves headroom.
pub(crate) const TRAINING_MAX_ALLTOALL_ROWS: u32 = 1 << 18;

/// (row count symbol, top_k, width) from an expert-row shape [Tokens, top_k, width].
fn expert_rows(name: &str, value: Tensor) -> (RowCountSource, u32, Dim) {
    let tensor_info = dsl::tensor_info(value);
    match tensor_info.shape.as_slice() {
        [Extent::BatchRows(source) | Extent::BatchRowsOn(source, _), Extent::Fixed(top_k), Extent::Fixed(width)] => (*source, top_k.get(), width.clone()),
        _ => panic!("{name}: {} must be [Tokens, top_k, width]", tensor_info.name),
    }
}

/// (local experts, n, k) of an expert weight [local experts, n, k].
fn expert_weight_dims(name: &str, weight: Tensor) -> (u32, Dim, Dim) {
    let weight_info = dsl::tensor_info(weight);
    match weight_info.shape.as_slice() {
        [experts, rows, columns] => (experts.fixed().get(), rows.fixed().clone(), columns.fixed().clone()),
        _ => panic!("{name}: {} must be [local experts, n, k]", weight_info.name),
    }
}

/// Expert GEMM (forward, NT): input [Tokens, top_k, k] · weight[local experts, n, k]ᵀ → [Tokens, top_k, n]. → L1 `grouped_gemm`
/// (the config's n and k are the weight's rows and columns, local_ppm is the load distribution of this rank's experts; the Input
/// is the EP group's total assignments).
pub fn grouped_gemm(name: &str, input: Tensor, weight: Tensor, expert_parallel: &ExpertParallelTraining) -> Tensor {
    let (row_count_source, top_k, input_width) = expert_rows(name, input);
    let (experts, weight_rows, weight_columns) = expert_weight_dims(name, weight);
    assert_eq!(input_width, weight_columns, "{name}: the input must be as wide as weight's column count");
    assert_eq!(experts as usize, expert_parallel.local_ppm.len(), "{name}: weight's expert count must equal the local expert count");
    let dtype = dsl::tensor_info(weight).dtype;
    let op_description = GroupedGemmOpDescription {
        config: GroupedGemmKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            n: weight_rows.clone(),
            k: weight_columns,
            dtype,
            local_ppm: expert_parallel.local_ppm.clone(),
            max_global_expert_selections: Some(TRAINING_MAX_GLOBAL_EXPERT_SELECTIONS),
        },
        token_rows: row_count_source,
        selections_per_row: expert_parallel.global_expert_selections(1),
    };
    let output = NewOutput {
        name: format!("{name}.output"),
        shape: vec![Extent::BatchRows(row_count_source), Extent::Fixed(Dim::lit(top_k)), Extent::Fixed(weight_rows)],
        dtype,
    };
    dsl::record_op(name, Box::new(op_description), vec![input, weight], vec![output], vec![])[0]
}

/// The expert GEMM's dgrad (NN): output_grad [Tokens, top_k, n] · weight[local experts, n, k] → [Tokens, top_k, k]. Uses L1
/// `grouped_gemm` with n and k swapped in the config (same flops; the layout is NN instead of NT, which is not measured separately).
pub fn grouped_gemm_dgrad(name: &str, output_grad: Tensor, weight: Tensor, expert_parallel: &ExpertParallelTraining) -> Tensor {
    let (row_count_source, top_k, gradient_width) = expert_rows(name, output_grad);
    let (experts, weight_rows, weight_columns) = expert_weight_dims(name, weight);
    assert_eq!(gradient_width, weight_rows, "{name}: the output gradient must be as wide as weight's row count");
    assert_eq!(experts as usize, expert_parallel.local_ppm.len(), "{name}: weight's expert count must equal the local expert count");
    let dtype = dsl::tensor_info(weight).dtype;
    let op_description = GroupedGemmOpDescription {
        config: GroupedGemmKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            n: weight_columns.clone(),
            k: weight_rows,
            dtype,
            local_ppm: expert_parallel.local_ppm.clone(),
            max_global_expert_selections: Some(TRAINING_MAX_GLOBAL_EXPERT_SELECTIONS),
        },
        token_rows: row_count_source,
        selections_per_row: expert_parallel.global_expert_selections(1),
    };
    let output = NewOutput {
        name: format!("{name}.output"),
        shape: vec![Extent::BatchRows(row_count_source), Extent::Fixed(Dim::lit(top_k)), Extent::Fixed(weight_columns)],
        dtype,
    };
    dsl::record_op(name, Box::new(op_description), vec![output_grad, weight], vec![output], vec![])[0]
}

/// Gradient of the expert weights: per local expert, weight_grad[n, k] = output_gradᵀ · input (reduced over the expert's rows),
/// written to a new full fp32 gradient [local experts, n, k], which is later reduce-scattered in the eFSDP group into the sharded
/// gradient buffer. → L1 `grouped_gemm_wgrad`. output_grad [Tokens, top_k, n], input [Tokens, top_k, k].
pub fn grouped_gemm_wgrad(name: &str, output_grad: Tensor, input: Tensor, expert_parallel: &ExpertParallelTraining) -> Tensor {
    let (row_count_source, _, output_width) = expert_rows(name, output_grad);
    let (input_row_count_source, _, input_width) = expert_rows(name, input);
    assert_eq!(row_count_source, input_row_count_source, "{name}: the output gradient and the input have different row counts");
    let dtype = dsl::tensor_info(input).dtype;
    let local_experts = expert_parallel.local_ppm.len() as u32;
    let op_description = GroupedGemmWgradOpDescription {
        config: GroupedGemmWgradKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            n: output_width.clone(),
            k: input_width.clone(),
            dtype,
            local_ppm: expert_parallel.local_ppm.clone(),
        },
        row_count_source,
        expert_parallel: expert_parallel.clone(),
    };
    let output = NewOutput {
        name: format!("{name}.output"),
        shape: vec![Extent::Fixed(Dim::param("local_experts", local_experts)), Extent::Fixed(output_width), Extent::Fixed(input_width)],
        dtype: DType::Fp32,
    };
    dsl::record_op(name, Box::new(op_description), vec![output_grad, input], vec![output], vec![])[0]
}

struct GroupedGemmWgradOpDescription {
    config: GroupedGemmWgradKernelConfig,
    row_count_source: RowCountSource,
    expert_parallel: ExpertParallelTraining,
}

impl OpDescription for GroupedGemmWgradOpDescription {
    fn fold_key(&self) -> String {
        format!("grouped_gemm_wgrad {:?} rows={:?} ep={}", self.config, self.row_count_source, self.expert_parallel.group.rank_count)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<GroupedGemmWgradSpec>(call_name, config.compute_dtype())?;
        let kernel = GroupedGemmWgradKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltGroupedGemmWgradOp { name, kernel, row_count_source: self.row_count_source, expert_parallel: self.expert_parallel.clone() }))
    }
}

struct BuiltGroupedGemmWgradOp {
    name: String,
    kernel: GroupedGemmWgradKernel,
    row_count_source: RowCountSource,
    expert_parallel: ExpertParallelTraining,
}

impl BuiltOp for BuiltGroupedGemmWgradOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let global_expert_selections = self.expert_parallel.global_expert_selections(batch.resolve_row_count(self.row_count_source));
        eval_atomic_op(&self.kernel, GroupedGemmWgradKernelInput { global_expert_selections }, active, evaluator);
    }
}
