//! MoE 训练（EP）的 op 签名：dispatch / combine → L1 `moe_alltoall`，专家 gemm → L1 `grouped_gemm`（forward 和 dgrad），
//! 专家 weight 梯度 → 新契约 L1 `grouped_gemm_wgrad`。
//!
//! 行的约定：一个 EP rank 收到的专家行（token, 专家）在均匀路由、EP rank 间均衡时期望是 本地 token 数 × top_k，所以专家侧
//! 的激活写成 [Tokens, top_k, 宽]：行数仍是每迭代的 `RowCountSource::Tokens`，字节数是真实的专家行数。
//!
//! all-to-all 的 backend 名是占位：实际应是 DeepEP internode 式按节点去重的分层 all-to-all（先 RDMA 到目标节点、再
//! 节点内 NVLink 转发）；现有 `moe_alltoall` 是 FlashInfer MNNVL 的单层 all-to-all，跨节点的曲线要另测。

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

/// 训练的 EP 部署：EP 组、路由规则、本 rank 本地专家的负载分布。
#[derive(Clone, Debug)]
pub struct ExpertParallelTraining {
    pub group: CommunicationGroup,
    pub num_experts: u32,
    pub top_k: u32,
    /// 本 rank 的 num_experts / ep_size 个专家各自的 ppm（均匀路由时每个都是 1e6 / num_experts）。
    pub local_ppm: Vec<u32>,
}

impl ExpertParallelTraining {
    /// 一个 token 平均发往几个不同的 EP rank（top_k 个专家无放回地从 num_experts 里选，每个 rank 有 num_experts / ep_size 个）。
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

    /// 一次 all-to-all 线上的行数：每个 (token, 不同的目标 rank) 一行。均衡时最忙的发送方和接收方相同。
    pub fn wire_rows(&self, tokens: u32) -> u32 {
        (f64::from(tokens) * self.destinations_per_token()).round() as u32
    }

    /// grouped gemm 的 Input：EP 组里全部 token × top_k（各 rank 本地 token 数相同）。
    fn global_expert_selections(&self, tokens: u32) -> u32 {
        tokens * self.top_k * self.group.rank_count
    }
}

// ───────────────────────── dispatch / combine ─────────────────────────

/// EP 的 all-to-all。input 的第一维是本地 token（`RowCountSource::Tokens`），消息每行是 input 最后一维 × bf16；
/// 线上行数 = 本地 token 数 × 每 token 的不同目标 rank 数（[`ExpertParallelTraining::wire_rows`]），发送和接收相同。
/// routing 是 top-k 的权重和下标（dispatch 用下标、combine 用权重，按 kernel 内部融合计）。输出 output_shape。
///
/// - `Dispatch`：本地 token [Tokens, hidden] → 专家侧 [Tokens, top_k, hidden]（按专家排好的行，展开在 kernel 里）；
///   combine 的 backward 也是这个方向（输出梯度发往专家）。
/// - `Combine`：专家输出 [Tokens, top_k, hidden] → 本地 [Tokens, hidden]（每个目标 rank 先把自己那几个专家的加权和
///   归成一行再发回，接收方把几行相加）；dispatch 的 backward 也是这个方向。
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

// ───────────────────────── 专家 gemm ─────────────────────────

/// 训练专家 gemm（forward 和 dgrad 的 `grouped_gemm`）扫 `global_expert_selections` 的上界：一个 micro-batch 在 EP 组里
/// 有几十万到几百万次分配（128k、CP8、EP16 是 2^21，256k 是 2^22），与 `grouped_gemm_wgrad` 的网格同样到 2^23。
const TRAINING_MAX_GLOBAL_EXPERT_SELECTIONS: u32 = 1 << 23;

/// moe_alltoall 训练行轴上界：128k 序列每 rank 线上 8.6–10.7 万行，256k 翻倍到约 21.4 万行，取 2^18 留余量。
pub(crate) const TRAINING_MAX_ALLTOALL_ROWS: u32 = 1 << 18;

/// 专家行的形状 [Tokens, top_k, 宽] 里的 (行数符号, top_k, 宽)。
fn expert_rows(name: &str, value: Tensor) -> (RowCountSource, u32, Dim) {
    let tensor_info = dsl::tensor_info(value);
    match tensor_info.shape.as_slice() {
        [Extent::BatchRows(source) | Extent::BatchRowsOn(source, _), Extent::Fixed(top_k), Extent::Fixed(width)] => (*source, top_k.get(), width.clone()),
        _ => panic!("{name}: {} 应为 [Tokens, top_k, 宽]", tensor_info.name),
    }
}

/// 专家 weight [本地专家数, n, k] 的 (本地专家数, n, k)。
fn expert_weight_dims(name: &str, weight: Tensor) -> (u32, Dim, Dim) {
    let weight_info = dsl::tensor_info(weight);
    match weight_info.shape.as_slice() {
        [experts, rows, columns] => (experts.fixed().get(), rows.fixed().clone(), columns.fixed().clone()),
        _ => panic!("{name}: {} 应为 [本地专家数, n, k]", weight_info.name),
    }
}

/// 专家 gemm（forward NT）：input [Tokens, top_k, k] · weight[本地专家, n, k]ᵀ → [Tokens, top_k, n]。→ L1 `grouped_gemm`
/// （config 的 n、k 是 weight 的行、列，local_ppm 是本 rank 专家的负载分布；Input 是 EP 组的全部分配数）。
pub fn grouped_gemm(name: &str, input: Tensor, weight: Tensor, expert_parallel: &ExpertParallelTraining) -> Tensor {
    let (row_count_source, top_k, input_width) = expert_rows(name, input);
    let (experts, weight_rows, weight_columns) = expert_weight_dims(name, weight);
    assert_eq!(input_width, weight_columns, "{name}: 输入宽度应为 weight 的列数");
    assert_eq!(experts as usize, expert_parallel.local_ppm.len(), "{name}: weight 的专家数应等于本地专家数");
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

/// 专家 gemm 的 dgrad（NN）：output_grad [Tokens, top_k, n] · weight[本地专家, n, k] → [Tokens, top_k, k]。复用 L1
/// `grouped_gemm`，config 的 n、k 对调（flops 相同；布局从 NT 换成 NN，没有单独测）。
pub fn grouped_gemm_dgrad(name: &str, output_grad: Tensor, weight: Tensor, expert_parallel: &ExpertParallelTraining) -> Tensor {
    let (row_count_source, top_k, gradient_width) = expert_rows(name, output_grad);
    let (experts, weight_rows, weight_columns) = expert_weight_dims(name, weight);
    assert_eq!(gradient_width, weight_rows, "{name}: 输出梯度宽度应为 weight 的行数");
    assert_eq!(experts as usize, expert_parallel.local_ppm.len(), "{name}: weight 的专家数应等于本地专家数");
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

/// 专家 weight 的梯度：每个本地专家 weight_grad[n, k] = output_gradᵀ · input（归约维是这个专家的行数），写进新分配的
/// fp32 完整梯度 [本地专家, n, k]（之后在 eFSDP 组内 reduce-scatter 进分片的梯度缓冲）。→ 新契约 L1 `grouped_gemm_wgrad`。
/// output_grad [Tokens, top_k, n]，input [Tokens, top_k, k]。
pub fn grouped_gemm_wgrad(name: &str, output_grad: Tensor, input: Tensor, expert_parallel: &ExpertParallelTraining) -> Tensor {
    let (row_count_source, _, output_width) = expert_rows(name, output_grad);
    let (input_row_count_source, _, input_width) = expert_rows(name, input);
    assert_eq!(row_count_source, input_row_count_source, "{name}: 输出梯度和输入的行数不同");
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
