//! 逐层 n-gram embedding（PLE）→ L1 `ple_ngram_ids`、`embedding_row_gather`、`ple_gate`、`ple_short_conv`。
//! `embedding_row_gather` 也用于词表 embedding：从大表里按行取，表的行数和放在哪里是它的 config。

use crate::timing::kernels::{
    EmbeddingRowGatherKernel, EmbeddingRowGatherKernelConfig, EmbeddingRowGatherKernelInput, EmbeddingRowGatherSpec, PleGateKernel, PleGateKernelConfig, PleGateKernelInput,
    PleGateSpec, PleNgramIdsKernel, PleNgramIdsKernelConfig, PleNgramIdsKernelInput, PleNgramIdsSpec, PleShortConvKernel, PleShortConvKernelConfig, PleShortConvKernelInput,
    PleShortConvSpec,
};
use crate::timing::bridge::DType;
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription};

/// 按行取的大表。table 是 [行数, head_dim]；一个 token 取 heads 行。
#[derive(Clone, Debug)]
pub struct RowGatherTable {
    pub table: Tensor,
    pub heads: u32,
    /// "device"（显存）或 "host_uva"（锁页内存，GPU 经 UVA 读）。
    pub residency: String,
}

/// 每个 token 按 row_ids [rows, heads] 从表里取 heads 行，原样拼成 [rows, heads·head_dim]。
pub fn embedding_row_gather(name: &str, row_ids: Tensor, source: &RowGatherTable) -> Tensor {
    let (id_info, table_info) = (dsl::tensor_info(row_ids), dsl::tensor_info(source.table));
    assert_eq!(id_info.last_fixed_dimension().get(), source.heads, "{name}: 每个 token 应有 {} 个行号", source.heads);
    let head_dim = table_info.last_fixed_dimension().clone();
    let op_description = EmbeddingRowGatherOpDescription {
        config: EmbeddingRowGatherKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_heads: source.heads,
            head_dim: head_dim.get(),
            table_rows: u64::from(table_info.shape[0].fixed().get()),
            residency: source.residency.clone(),
            weight_dtype: table_info.dtype,
        },
        row_count_source: id_info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![id_info.shape[0].clone(), Extent::Fixed(head_dim * source.heads)], dtype: table_info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![row_ids, source.table], vec![output], vec![])[0]
}

/// 每个 token 的 n-gram 行号：看前面 context_length 个 token，每种 n-gram 有 heads_per_ngram 个头。每个 token 要先找到自己的请求，
/// 所以 L1 的 Input 带请求数 requests。返回 [rows, context_length·heads_per_ngram]（行号是整数，借 Fp32 表示 4 字节）。
pub fn ple_ngram_ids(name: &str, token_ids: Tensor, requests: RowCountSource, context_length: u32, heads_per_ngram: u32) -> Tensor {
    let info = dsl::tensor_info(token_ids);
    let op_description = PleNgramIdsOpDescription {
        config: PleNgramIdsKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), ngram_context_len: context_length, heads_per_ngram },
        row_count_source: info.row_count_source(),
        requests,
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![info.shape[0].clone(), Extent::Fixed(Dim::from(context_length * heads_per_ngram))], dtype: DType::Fp32 };
    dsl::record_op(name, Box::new(op_description), vec![token_ids], vec![output], vec![])[0]
}

/// 查到的 key 和每路残差流的相似度算出门，乘上各路共用的 value 再归一化。key 和 streams 是 [rows, stream_count·hidden]，
/// value 是 [rows, hidden]。返回和流同形的门控 value。
pub fn ple_gate(name: &str, key: Tensor, value: Tensor, streams: Tensor, stream_count: u32) -> Tensor {
    let (info, hidden) = (dsl::tensor_info(streams), value.last_dim());
    dsl::expect_shape(name, key, &info.shape);
    assert_eq!(info.last_fixed_dimension().get(), stream_count * hidden.get(), "{name}: 流的宽度应为路数·hidden");
    let op_description = PleGateOpDescription {
        config: PleGateKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), hidden_size: hidden.get(), hc_mult: stream_count, dtype: info.dtype },
        row_count_source: info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: info.shape.clone(), dtype: info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![key, value, streams], vec![output], vec![])[0]
}

/// 一次短卷积发射覆盖的请求。
#[derive(Clone, Copy, Debug)]
pub struct PleShortConvRequests {
    /// L1 的 mode："decode"（每请求一个 token）、"spec"（投机验证，状态按接受的位置回滚）、"prefill"。
    pub mode: &'static str,
    pub requests: RowCountSource,
    pub tokens_per_request: RowCountSource,
}

/// 逐通道的空洞因果短卷积：原地更新每请求的历史 state [Requests, channels, (kernel_size-1)·dilation]，结果加进 streams（原地）。
pub fn ple_short_conv(name: &str, input: Tensor, streams: Tensor, state: Tensor, dilation: u32, launch: PleShortConvRequests) {
    let info = dsl::tensor_info(input);
    let state_length = state.last_dim().get();
    assert_eq!(state_length % dilation, 0, "{name}: 历史长度 {state_length} 应为 (kernel_size-1)·dilation");
    let op_description = PleShortConvOpDescription {
        config: PleShortConvKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            channels: info.last_fixed_dimension().get(),
            kernel_size: state_length / dilation + 1,
            dilation,
            mode: launch.mode.to_string(),
            dtype: info.dtype,
        },
        launch,
    };
    dsl::record_op(name, Box::new(op_description), vec![input, streams, state], vec![], vec![streams, state]);
}

struct EmbeddingRowGatherOpDescription {
    config: EmbeddingRowGatherKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for EmbeddingRowGatherOpDescription {
    fn fold_key(&self) -> String {
        format!("embedding_row_gather {:?} num_tokens={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<EmbeddingRowGatherSpec>(call_name, config.compute_dtype())?;
        let kernel = EmbeddingRowGatherKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltEmbeddingRowGatherOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltEmbeddingRowGatherOp {
    name: String,
    kernel: EmbeddingRowGatherKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltEmbeddingRowGatherOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, EmbeddingRowGatherKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

struct PleNgramIdsOpDescription {
    config: PleNgramIdsKernelConfig,
    row_count_source: RowCountSource,
    requests: RowCountSource,
}

impl OpDescription for PleNgramIdsOpDescription {
    fn fold_key(&self) -> String {
        format!("ple_ngram_ids {:?} num_tokens={:?} num_reqs={:?}", self.config, self.row_count_source, self.requests)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<PleNgramIdsSpec>(call_name, config.compute_dtype())?;
        let kernel = PleNgramIdsKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltPleNgramIdsOp { name, kernel, row_count_source: self.row_count_source, requests: self.requests }))
    }
}

struct BuiltPleNgramIdsOp {
    name: String,
    kernel: PleNgramIdsKernel,
    row_count_source: RowCountSource,
    requests: RowCountSource,
}

impl BuiltOp for BuiltPleNgramIdsOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let input = PleNgramIdsKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source), num_reqs: batch.resolve_row_count(self.requests) };
        eval_atomic_op(&self.kernel, input, active, evaluator);
    }
}

struct PleGateOpDescription {
    config: PleGateKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for PleGateOpDescription {
    fn fold_key(&self) -> String {
        format!("ple_gate {:?} num_tokens={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<PleGateSpec>(call_name, config.compute_dtype())?;
        let kernel = PleGateKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltPleGateOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltPleGateOp {
    name: String,
    kernel: PleGateKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltPleGateOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, PleGateKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

struct PleShortConvOpDescription {
    config: PleShortConvKernelConfig,
    launch: PleShortConvRequests,
}

impl OpDescription for PleShortConvOpDescription {
    fn fold_key(&self) -> String {
        format!("ple_short_conv {:?} {:?}", self.config, self.launch)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<PleShortConvSpec>(call_name, config.compute_dtype())?;
        let kernel = PleShortConvKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltPleShortConvOp { name, kernel, launch: self.launch }))
    }
}

struct BuiltPleShortConvOp {
    name: String,
    kernel: PleShortConvKernel,
    launch: PleShortConvRequests,
}

impl BuiltOp for BuiltPleShortConvOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let input = PleShortConvKernelInput { batch_size: batch.resolve_row_count(self.launch.requests), query_len: batch.resolve_row_count(self.launch.tokens_per_request) };
        eval_atomic_op(&self.kernel, input, active, evaluator);
    }
}
