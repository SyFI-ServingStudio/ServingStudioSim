//! mHC（多路残差流）→ L1 `mhc_pre_rms_norm`、`mhc_fused_post_pre_rms_norm`、`mhc_fused_sum_post_pre_rms_norm`、`mhc_post`、`mhc_shifted_pre`、
//! `mhc_terminal_head`、`mega_mhc`，以及复合 L2 op `MhcTerminalPostOp`。
//!
//! 残差流是 [rows, hc_mult, hidden]。pre 从流里混出子层输入并做 RMSNorm；fused 先把上一个子层的输出写回流（post），
//! 再为下一个子层混出输入（pre）。

use crate::common::gpu::sm_count;
use crate::unison::op::compound::mhc_terminal_post::SPLIT_POST_MIN_TOKENS;
use crate::unison::op::compound::mhc_terminal_post::{MhcTerminalPostConfig, MhcTerminalPostInput, MhcTerminalPostOp};
use crate::timing::bridge::DType;
use crate::timing::kernels::{MhcFusedPostPreRmsNormKernel, MhcFusedSumKernelConfig, MhcFusedSumPostPreRmsNormKernel, MhcFusedSumPostPreRmsNormSpec, MhcPreRmsNormKernel, MhcRmsNormKernelConfig, MhcRmsNormKernelInput};
use crate::timing::kernels::{MegaMhcKernel, MegaMhcKernelConfig, MegaMhcKernelInput, MegaMhcSpec, MhcFusedPostPreRmsNormSpec, MhcPostKernel, MhcPostSpec, MhcPreRmsNormSpec, MhcShiftedPreKernel, MhcShiftedPreSpec, MhcTerminalHeadSpec};
use crate::timing::{BackendDefaults, BuildError, KernelConfig, CostNode, CostTreeBuilder, Evaluator, LeafMetrics, PerfApiBridge, Probe};
use crate::timing::Dim;
use crate::unison::batch::{BatchPredicate, IterationBatch, RowCountSource};
use crate::unison::config_constants::ConfigConstants;
use crate::unison::dsl::{self, Approximation, Extent, NewOutput, Tensor};
use crate::unison::op::math::{MhcMath, OpMath, MHC_POST_MULTIPLIER};
use crate::unison::op::single_launch::{LaunchRule, Rows, SingleLaunch};
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription, OperandNames};
use crate::unison::op::workspace::{Workspace, WorkspaceQuery};

/// post 把子层输出加回残差流时，新的流写在哪。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamUpdate {
    /// 覆盖旧的流（vLLM tilelang kernel 的 `reuse_residual=True`）。
    InPlace,
    /// 新开一块，旧的流不变（`reuse_residual=False`，以及 `mhc_post_tilelang`）。
    NewTensor,
}

impl StreamUpdate {
    /// (新开的输出, 原地写的张量)。
    fn outputs(self, name: &str, residual_stream: Tensor) -> (Vec<NewOutput>, Vec<Tensor>) {
        let info = dsl::tensor_info(residual_stream);
        match self {
            StreamUpdate::InPlace => (vec![], vec![residual_stream]),
            StreamUpdate::NewTensor => (vec![NewOutput { name: format!("{name}.residual_stream"), shape: info.shape, dtype: info.dtype }], vec![]),
        }
    }
}

/// 一个子层边界的 pre 读的权重和常数，和 post 怎么写流。
#[derive(Clone, Copy, Debug)]
pub struct MhcBoundary {
    /// 混合系数的投影 [hc·(2 + hc), hc·hidden] fp32。
    pub projection: Tensor,
    /// [3] fp32。
    pub scale: Tensor,
    /// [hc·(2 + hc)] fp32。
    pub base: Tensor,
    /// 子层输入那个 RMSNorm 的权重 [hidden]。
    pub norm: Tensor,
    pub math: MhcMath,
    pub stream_update: StreamUpdate,
}

impl MhcBoundary {
    /// 声明 `{layer_prefix}.hc_{sublayer}_{fn,scale,base}` 和 `{layer_prefix}.{norm_name}.weight`。projection_checkpoint_dtype 是投影在
    /// checkpoint 里的 dtype（引擎里是 fp32），没核对过的给 None。
    pub fn declare(layer_prefix: &str, sublayer: &str, norm_name: &str, hc_mult: &Dim, hidden: &Dim, projection_checkpoint_dtype: Option<DType>, constants: &ConfigConstants, stream_update: StreamUpdate) -> Self {
        let mix_width = hc_mult.clone() * (hc_mult.clone() + 2);
        let name = |local: &str| format!("{layer_prefix}.hc_{sublayer}_{local}");
        MhcBoundary {
            projection: dsl::parameter_converted_from(&name("fn"), vec![mix_width.clone(), hc_mult.clone() * hidden.clone()], DType::Fp32, projection_checkpoint_dtype),
            scale: dsl::parameter(&name("scale"), vec![Dim::lit(3)], DType::Fp32),
            base: dsl::parameter(&name("base"), vec![mix_width], DType::Fp32),
            norm: dsl::parameter(&format!("{layer_prefix}.{norm_name}.weight"), vec![hidden.clone()], DType::Bf16),
            math: MhcMath {
                mixing_norm_eps: constants.rms_norm_eps,
                pre_eps: constants.hc_eps,
                sinkhorn_eps: constants.hc_eps,
                sinkhorn_iterations: constants.hc_sinkhorn_iterations,
                post_multiplier: MHC_POST_MULTIPLIER,
                output_norm_eps: constants.rms_norm_eps,
            },
            stream_update,
        }
    }

    fn weights(&self) -> [Tensor; 4] {
        [self.projection, self.scale, self.base, self.norm]
    }
}

/// 一个边界的 pre 算出、下一个边界的 post 用的 fp32 混合系数：post [rows, hc, 1]，comb [rows, hc, hc]。跟着残差流走。
#[derive(Clone, Copy, Debug)]
pub struct MhcMix {
    pub post: Tensor,
    pub comb: Tensor,
}

impl MhcMix {
    /// 每行的形状：[post, comb]。
    fn row_shapes(hc_mult: &Dim) -> [Vec<Dim>; 2] {
        [vec![hc_mult.clone(), Dim::lit(1)], vec![hc_mult.clone(), hc_mult.clone()]]
    }

    /// 程序的输入端口 `post_mix`、`comb_mix`：从中间一层开始的程序用。
    pub fn input_ports(row_count_source: RowCountSource, hc_mult: &Dim) -> Self {
        let [post, comb] = Self::row_shapes(hc_mult).map(|row| [Extent::BatchRows(row_count_source)].into_iter().chain(row.into_iter().map(Extent::Fixed)).collect::<Vec<_>>());
        MhcMix { post: dsl::input_port("post_mix", post, DType::Fp32, false), comb: dsl::input_port("comb_mix", comb, DType::Fp32, false) }
    }

    /// 交给下一个程序，端口名同 [`Self::input_ports`]。
    pub fn output_ports(self) {
        dsl::output_port("post_mix", vec![self.post]);
        dsl::output_port("comb_mix", vec![self.comb]);
    }

    pub fn select(predicate: &BatchPredicate, when_true: Self, when_false: Self) -> Self {
        MhcMix {
            post: dsl::select(predicate, when_true.post, when_false.post, "mhc.post_mix"),
            comb: dsl::select(predicate, when_true.comb, when_false.comb, "mhc.comb_mix"),
        }
    }
}

/// 流 [rows, hc_mult, hidden] 的 config。backends 留空，编译时按 kind 查部署的默认。
fn config(residual_stream: Tensor) -> (MhcRmsNormKernelConfig, RowCountSource) {
    let residual_stream_info = dsl::tensor_info(residual_stream);
    let [row_extent, hc_mult, hidden] = residual_stream_info.shape.as_slice() else { panic!("{} 应为 [rows, hc_mult, hidden]", residual_stream_info.name) };
    let config = MhcRmsNormKernelConfig {
        backends: Vec::new(),
        gpu_name: dsl::gpu_name(),
        hidden_size: hidden.fixed().clone(),
        hc_mult: hc_mult.fixed().get(),
        hidden_dtype: residual_stream_info.dtype,
    };
    (config, row_extent.row_count_source())
}

fn sublayer_input(name: &str, residual_stream: Tensor) -> NewOutput {
    let residual_stream_info = dsl::tensor_info(residual_stream);
    NewOutput { name: format!("{name}.output"), shape: vec![residual_stream_info.shape[0].clone(), residual_stream_info.shape[2].clone()], dtype: residual_stream_info.dtype }
}

/// pre 的新输出：子层输入、下一次 post 用的两份混合系数。
fn pre_outputs(name: &str, residual_stream: Tensor) -> Vec<NewOutput> {
    let stream_shape = residual_stream.shape();
    let [post, comb] = MhcMix::row_shapes(stream_shape[1].fixed());
    let mix = |local: &str, row: Vec<Dim>| NewOutput {
        name: format!("{name}.{local}"),
        shape: [stream_shape[0].clone()].into_iter().chain(row.into_iter().map(Extent::Fixed)).collect(),
        dtype: DType::Fp32,
    };
    vec![sublayer_input(name, residual_stream), mix("post_mix", post), mix("comb_mix", comb)]
}

/// 第一个子层前：从流混出子层输入并 RMSNorm。返回 ([rows, hidden], 混合系数)。
pub fn mhc_pre_rms_norm(name: &str, residual_stream: Tensor, boundary: &MhcBoundary) -> (Tensor, MhcMix) {
    let (config, row_count_source) = config(residual_stream);
    let reads = [residual_stream].into_iter().chain(boundary.weights()).collect();
    let description = MhcPreRmsNormOpDescription { config, row_count_source, has_weights: true };
    let outputs = dsl::record_op_with_math(name, Box::new(description), OpMath::Mhc(boundary.math), reads, pre_outputs(name, residual_stream), vec![]);
    (outputs[0], MhcMix { post: outputs[1], comb: outputs[2] })
}

/// 训练 forward 用的 [`mhc_pre_rms_norm`]：计价相同，不列权重和混合系数。训练程序的 backward 还没有写这些权重的梯度，声明了参数
/// `report::check` 会报缺梯度，常驻显存也会变。
pub fn mhc_pre_rms_norm_without_weights(name: &str, residual_stream: Tensor) -> Tensor {
    let (config, row_count_source) = config(residual_stream);
    let output = sublayer_input(name, residual_stream);
    dsl::record_op(name, Box::new(MhcPreRmsNormOpDescription { config, row_count_source, has_weights: false }), vec![residual_stream], vec![output], vec![])[0]
}

/// 子层之间：用上一个边界的 mix 把 sublayer_output 写回流（写在哪见 [`StreamUpdate`]），再为下一个子层混出输入。返回 (流, 下一个子层的输入, 新的混合系数)。
pub fn mhc_fused_post_pre_rms_norm(name: &str, sublayer_output: Tensor, residual_stream: Tensor, mix: MhcMix, boundary: &MhcBoundary) -> (Tensor, Tensor, MhcMix) {
    let (config, row_count_source) = config(residual_stream);
    assert_eq!(dsl::tensor_info(sublayer_output).shape[1], dsl::tensor_info(residual_stream).shape[2], "{name}: 子层输出宽度应为 hidden");
    let reads = [sublayer_output, residual_stream, mix.post, mix.comb].into_iter().chain(boundary.weights()).collect();
    record_post_pre(name, Box::new(MhcFusedPostPreRmsNormOpDescription { config, row_count_source }), reads, residual_stream, boundary)
}

/// 同 [`mhc_fused_post_pre_rms_norm`]，上一个子层的输出还没加起来：partials 各路部分和与 shared 在 post 里一起求和。
pub fn mhc_fused_sum_post_pre_rms_norm(name: &str, partials: &[Tensor], shared: Tensor, residual_stream: Tensor, mix: MhcMix, boundary: &MhcBoundary)
    -> (Tensor, Tensor, MhcMix) {
    let (config, row_count_source) = config(residual_stream);
    let op_description = MhcFusedSumPostPreRmsNormOpDescription { config: sum_config(name, config, partials, shared, residual_stream), row_count_source };
    let reads = partials.iter().copied().chain([shared, residual_stream, mix.post, mix.comb]).chain(boundary.weights()).collect();
    record_post_pre(name, Box::new(op_description), reads, residual_stream, boundary)
}

fn record_post_pre(name: &str, op_description: Box<dyn OpDescription>, reads: Vec<Tensor>, residual_stream: Tensor, boundary: &MhcBoundary) -> (Tensor, Tensor, MhcMix) {
    let (new_stream, in_place) = boundary.stream_update.outputs(name, residual_stream);
    let new_outputs = pre_outputs(name, residual_stream).into_iter().chain(new_stream).collect();
    let outputs = dsl::record_op_with_math(name, op_description, OpMath::Mhc(boundary.math), reads, new_outputs, in_place);
    (outputs.get(3).copied().unwrap_or(residual_stream), outputs[0], MhcMix { post: outputs[1], comb: outputs[2] })
}

fn sum_config(name: &str, mhc: MhcRmsNormKernelConfig, partials: &[Tensor], shared: Tensor, residual_stream: Tensor) -> MhcFusedSumKernelConfig {
    for &addend in partials.iter().chain([&shared]) {
        assert_eq!(dsl::tensor_info(addend).shape[1], dsl::tensor_info(residual_stream).shape[2], "{name}: 加数宽度应为 hidden");
    }
    MhcFusedSumKernelConfig {
        backends: Vec::new(),
        gpu_name: mhc.gpu_name,
        hidden_size: mhc.hidden_size,
        hc_mult: mhc.hc_mult,
        hidden_dtype: mhc.hidden_dtype,
        num_partials: partials.len() as u32,
        shared_addend: true,
    }
}

/// 最后一个子层之后：只做 post（写回流）。计价照搬 `MhcTerminalPostOp`：fused 减 pre 的差，行数至少 17。
pub fn mhc_terminal_post(name: &str, sublayer_output: Tensor, residual_stream: Tensor, mix: MhcMix, stream_update: StreamUpdate) -> Tensor {
    let (config, row_count_source) = config(residual_stream);
    let op_description = MhcTerminalPostOpDescription {
        config: MhcTerminalPostConfig { mhc: config, pre_backends: Vec::new(), fused_backends: Vec::new() },
        sum: None,
        row_count_source,
    };
    record_terminal_post(name, op_description, vec![sublayer_output, residual_stream, mix.post, mix.comb], residual_stream, stream_update)
}

/// 同 [`mhc_terminal_post`]，子层输出的各加数在 post 里求和（见 [`mhc_fused_sum_post_pre_rms_norm`]）。
pub fn mhc_terminal_sum_post(name: &str, partials: &[Tensor], shared: Tensor, residual_stream: Tensor, mix: MhcMix, stream_update: StreamUpdate) -> Tensor {
    let (config, row_count_source) = config(residual_stream);
    let op_description = MhcTerminalPostOpDescription {
        sum: Some(sum_config(name, config.clone(), partials, shared, residual_stream)),
        config: MhcTerminalPostConfig { mhc: config, pre_backends: Vec::new(), fused_backends: Vec::new() },
        row_count_source,
    };
    let reads = partials.iter().copied().chain([shared, residual_stream, mix.post, mix.comb]).collect();
    record_terminal_post(name, op_description, reads, residual_stream, stream_update)
}

fn record_terminal_post(name: &str, op_description: MhcTerminalPostOpDescription, reads: Vec<Tensor>, residual_stream: Tensor, stream_update: StreamUpdate) -> Tensor {
    let (new_stream, in_place) = stream_update.outputs(name, residual_stream);
    let outputs = dsl::record_op_with_math(name, Box::new(op_description), OpMath::MhcPost, reads, new_stream, in_place);
    dsl::approximate_last_call(Approximation::PriceOnly("the engine launches one post kernel; its price is the fused post+pre kernel minus the pre kernel"));
    outputs.first().copied().unwrap_or(residual_stream)
}

/// [`mhc_terminal_head`] 读的权重：projection [hc, hc·hidden]、scale [1]、base [hc] 都是 fp32，norm [hidden]。
#[derive(Clone, Copy, Debug)]
pub struct MhcHeadWeights {
    pub projection: Tensor,
    pub scale: Tensor,
    pub base: Tensor,
    pub norm: Tensor,
}

/// 最后一层之后：post、把各路混成一路（hc head）、RMSNorm，一次发射 → L1 `mhc_terminal_head`。返回 [rows, hidden]。
pub fn mhc_terminal_head(name: &str, sublayer_output: Tensor, residual_stream: Tensor, mix: MhcMix, weights: &MhcHeadWeights, constants: &ConfigConstants) -> Tensor {
    let (config, row_count_source) = config(residual_stream);
    let output = sublayer_input(name, residual_stream);
    let description = SingleLaunch::<MhcTerminalHeadSpec, _> { config, rule: Rows(row_count_source) };
    let math = OpMath::MhcHead { mixing_norm_eps: constants.rms_norm_eps, pre_eps: constants.hc_eps, output_norm_eps: constants.rms_norm_eps };
    let reads = vec![sublayer_output, residual_stream, mix.post, mix.comb, weights.projection, weights.scale, weights.base, weights.norm];
    dsl::record_op_with_math(name, Box::new(description), math, reads, vec![output], vec![])[0]
}

impl LaunchRule<MhcTerminalHeadSpec> for Rows {
    fn launch(&self, _: &MhcRmsNormKernelConfig, batch: &IterationBatch) -> (MhcRmsNormKernelInput, bool) {
        (MhcRmsNormKernelInput { num_tokens: batch.resolve_row_count(self.0) }, true)
    }
}

/// 流的形状：[rows, hc_mult, hidden]。
pub fn residual_stream_shape(row_count_source: RowCountSource, hc_mult: crate::timing::Dim, hidden: crate::timing::Dim) -> Vec<Extent> {
    vec![Extent::BatchRows(row_count_source), Extent::Fixed(hc_mult), Extent::Fixed(hidden)]
}

struct MhcPreRmsNormOpDescription {
    config: MhcRmsNormKernelConfig,
    row_count_source: RowCountSource,
    /// 只影响操作数名。
    has_weights: bool,
}

impl OpDescription for MhcPreRmsNormOpDescription {
    fn fold_key(&self) -> String {
        format!("mhc_pre_rms_norm {:?} num_tokens={:?}", self.config, self.row_count_source)
    }
    fn operand_names(&self) -> OperandNames {
        if !self.has_weights {
            return OperandNames { reads: &["residual_stream"], writes: &["output"] };
        }
        OperandNames { reads: &["residual_stream", "fn", "scale", "base", "norm"], writes: &["output", "next_post_mix", "next_comb_mix"] }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<MhcPreRmsNormSpec>(call_name, config.compute_dtype())?;
        let kernel = MhcPreRmsNormKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltMhcPreRmsNormOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

/// vLLM `model_executor/kernels/mhc/tilelang.py`, `_hc_prenorm_gemm_outputs`: per split of the inner dimension, the mixing
/// logits [rows, hc·(hc+2)] and the sum of squares [rows], fp32. The splits spread the kernel over the GPU's SMs
/// (`compute_num_split(64, hc·hidden, ceil(rows / 64))`).
pub(super) fn split_k_workspace(config: &MhcRmsNormKernelConfig, rows: u32) -> Option<Vec<Workspace>> {
    let inner = u64::from(config.hc_mult) * u64::from(config.hidden_size.get());
    let most_splits = (inner.div_ceil(64) / 4).max(1);
    let splits = (u64::from(sm_count(&config.gpu_name)?) / u64::from(rows.div_ceil(64).max(1))).clamp(1, most_splits);
    let outputs = u64::from(config.hc_mult * (config.hc_mult + 2));
    Some(vec![Workspace::during_launch("split_k", splits * u64::from(rows) * (outputs + 1) * 4)])
}

struct BuiltMhcPreRmsNormOp {
    name: String,
    kernel: MhcPreRmsNormKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltMhcPreRmsNormOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, MhcRmsNormKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
    /// See [`split_k_workspace`].
    fn workspace(&self, query: &WorkspaceQuery) -> Option<Vec<Workspace>> {
        let rows = query.batch.resolve_row_count(self.row_count_source);
        (query.backend == "vllm_tilelang").then(|| split_k_workspace(&self.kernel.config, rows)).flatten()
    }
}

struct MhcFusedPostPreRmsNormOpDescription {
    config: MhcRmsNormKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for MhcFusedPostPreRmsNormOpDescription {
    fn fold_key(&self) -> String {
        format!("mhc_fused_post_pre_rms_norm {:?} num_tokens={:?}", self.config, self.row_count_source)
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames {
            reads: &["sublayer_output", "residual_stream", "post_mix", "comb_mix", "fn", "scale", "base", "norm"],
            writes: &["output", "next_post_mix", "next_comb_mix", "residual_stream"],
        }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<MhcFusedPostPreRmsNormSpec>(call_name, config.compute_dtype())?;
        let kernel = MhcFusedPostPreRmsNormKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltMhcFusedPostPreRmsNormOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltMhcFusedPostPreRmsNormOp {
    name: String,
    kernel: MhcFusedPostPreRmsNormKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltMhcFusedPostPreRmsNormOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, MhcRmsNormKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
    /// See [`split_k_workspace`]. Up to 32 rows vLLM runs another kernel, which is not read yet.
    fn workspace(&self, query: &WorkspaceQuery) -> Option<Vec<Workspace>> {
        let rows = query.batch.resolve_row_count(self.row_count_source);
        (query.backend == "vllm_tilelang" && rows > 32).then(|| split_k_workspace(&self.kernel.config, rows)).flatten()
    }
}

struct MhcFusedSumPostPreRmsNormOpDescription {
    config: MhcFusedSumKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for MhcFusedSumPostPreRmsNormOpDescription {
    fn fold_key(&self) -> String {
        format!("mhc_fused_sum_post_pre_rms_norm {:?} num_tokens={:?}", self.config, self.row_count_source)
    }
    fn operand_names(&self) -> OperandNames {
        // 部分和的个数不定：只有一路时才有名字。
        if self.config.num_partials != 1 {
            return OperandNames::default();
        }
        OperandNames {
            reads: &["routed_output", "shared_output", "residual_stream", "post_mix", "comb_mix", "fn", "scale", "base", "norm"],
            writes: &["output", "next_post_mix", "next_comb_mix", "residual_stream"],
        }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<MhcFusedSumPostPreRmsNormSpec>(call_name, config.compute_dtype())?;
        let kernel = MhcFusedSumPostPreRmsNormKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltMhcFusedSumPostPreRmsNormOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltMhcFusedSumPostPreRmsNormOp {
    name: String,
    kernel: MhcFusedSumPostPreRmsNormKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltMhcFusedSumPostPreRmsNormOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, MhcRmsNormKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

struct MhcTerminalPostOpDescription {
    config: MhcTerminalPostConfig,
    /// 子层输出的各加数在 post 里求和时，代替 fused 那个 kernel。
    sum: Option<MhcFusedSumKernelConfig>,
    row_count_source: RowCountSource,
}

impl OpDescription for MhcTerminalPostOpDescription {
    fn fold_key(&self) -> String {
        format!("mhc_terminal_post {:?} sum={:?} num_tokens={:?}", self.config, self.sum, self.row_count_source)
    }
    fn operand_names(&self) -> OperandNames {
        match &self.sum {
            None => OperandNames { reads: &["sublayer_output", "residual_stream", "post_mix", "comb_mix"], writes: &["residual_stream"] },
            Some(sum) if sum.num_partials == 1 => {
                OperandNames { reads: &["routed_output", "shared_output", "residual_stream", "post_mix", "comb_mix"], writes: &["residual_stream"] }
            }
            Some(_) => OperandNames::default(),
        }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        // 内部 fused 和 pre 两个 kernel 各查一次；mhc.backends 不用（MhcTerminalPostOp 按两组 backends 各建一个 kernel）。
        let mut config = self.config.clone();
        config.pre_backends = backend_defaults.backends_for::<MhcPreRmsNormSpec>(call_name, config.mhc.compute_dtype())?;
        let op = match self.sum.clone() {
            None => {
                config.fused_backends = backend_defaults.backends_for::<MhcFusedPostPreRmsNormSpec>(call_name, config.mhc.compute_dtype())?;
                MhcTerminalPostOp::build(name, config, bridge)?
            }
            Some(mut sum) => {
                sum.backends = backend_defaults.backends_for::<MhcFusedSumPostPreRmsNormSpec>(call_name, sum.compute_dtype())?;
                MhcTerminalPostOp::build_after_moe_sum(name, config, sum, bridge)?
            }
        };
        Ok(Box::new(BuiltMhcTerminalPostOp { op, row_count_source: self.row_count_source }))
    }
}

struct BuiltMhcTerminalPostOp {
    op: MhcTerminalPostOp,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltMhcTerminalPostOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        self.op.compile(builder)
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let num_tokens = batch.resolve_row_count(self.row_count_source);
        if !active {
            // 照 MhcTerminalPostOp::eval：一个 slot，Input 是计价用的行数 max(行数, 17)；不对 fused / pre 求时。
            evaluator.push(LeafMetrics::ZERO, || MhcRmsNormKernelInput { num_tokens: num_tokens.max(SPLIT_POST_MIN_TOKENS) }.into());
            return;
        }
        self.op.eval(&MhcTerminalPostInput { num_tokens }, evaluator);
    }
}

// ───────────────────────── 单独的 post / pre 和写量化输出的 fused ─────────────────────────

/// 单独一次发射的 post：把 sublayer_output 写回流 → L1 `mhc_post`（和 [`mhc_terminal_post`] 的差值计价不同，这个 kind 是直接测的）。
/// 残差流的行数就是发射的行数。mixes 是上一次 pre 算出的系数，读其中的 post 和 res。
pub fn mhc_post(name: &str, sublayer_output: Tensor, residual_stream: Tensor, mixes: Tensor) {
    let (config, row_count_source) = config(residual_stream);
    dsl::record_op(name, Box::new(MhcPostOpDescription { config, row_count_source }), vec![sublayer_output, residual_stream, mixes], vec![], vec![residual_stream]);
}

struct MhcPostOpDescription {
    config: MhcRmsNormKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for MhcPostOpDescription {
    fn fold_key(&self) -> String {
        format!("mhc_post {:?} rows={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<MhcPostSpec>(call_name, config.compute_dtype())?;
        let kernel = MhcPostKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltMhcPostOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltMhcPostOp {
    name: String,
    kernel: MhcPostKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltMhcPostOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, MhcRmsNormKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

/// 单独一次发射的 pre，不含 norm：从流混出子层输入 [rows, hidden] → L1 `mhc_shifted_pre`。用 mixes 里上一次的 pre 系数混，再把这一次的
/// 系数原地写进去。
pub fn mhc_shifted_pre(name: &str, residual_stream: Tensor, mixes: Tensor) -> Tensor {
    let (config, row_count_source) = config(residual_stream);
    let output = sublayer_input(name, residual_stream);
    dsl::record_op(name, Box::new(MhcShiftedPreOpDescription { config, row_count_source }), vec![residual_stream, mixes], vec![output], vec![mixes])[0]
}

struct MhcShiftedPreOpDescription {
    config: MhcRmsNormKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for MhcShiftedPreOpDescription {
    fn fold_key(&self) -> String {
        format!("mhc_shifted_pre {:?} rows={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<MhcShiftedPreSpec>(call_name, config.compute_dtype())?;
        let kernel = MhcShiftedPreKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltMhcShiftedPreOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltMhcShiftedPreOp {
    name: String,
    kernel: MhcShiftedPreKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltMhcShiftedPreOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, MhcRmsNormKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

/// post + pre + norm，并把下一个子层的输入另写一份 MXFP8（scale 按 scale_layout 排）→ L1 `mega_mhc`。返回 (bf16, MXFP8)。
/// 读 mixes 里上一次的系数，原地换成这一次的。
pub fn mega_mhc(name: &str, sublayer_output: Tensor, residual_stream: Tensor, mixes: Tensor, scale_layout: &str) -> (Tensor, Tensor) {
    let (mhc, row_count_source) = config(residual_stream);
    let description = MegaMhcOpDescription {
        config: MegaMhcKernelConfig {
            backends: Vec::new(),
            gpu_name: mhc.gpu_name,
            hidden_size: mhc.hidden_size,
            hc_mult: mhc.hc_mult,
            hidden_dtype: mhc.hidden_dtype,
            sf_layout: scale_layout.to_string(),
        },
        row_count_source,
    };
    let bf16 = sublayer_input(name, residual_stream);
    let quantized = NewOutput { name: format!("{name}.mxfp8"), shape: bf16.shape.clone(), dtype: DType::Mxfp8E4m3 };
    let written = dsl::record_op(name, Box::new(description), vec![sublayer_output, residual_stream, mixes], vec![bf16, quantized], vec![residual_stream, mixes]);
    (written[0], written[1])
}

struct MegaMhcOpDescription {
    config: MegaMhcKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for MegaMhcOpDescription {
    fn fold_key(&self) -> String {
        format!("mega_mhc {:?} rows={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<MegaMhcSpec>(call_name, config.compute_dtype())?;
        let kernel = MegaMhcKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltMegaMhcOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltMegaMhcOp {
    name: String,
    kernel: MegaMhcKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltMegaMhcOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, MegaMhcKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}
