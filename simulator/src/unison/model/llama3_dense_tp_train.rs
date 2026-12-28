//! Llama-3 dense 训练，Megatron TP（DP1、PP1、单 stage），每 rank 的视角：照 `unison-sketch/prototype` 的训练原型移植。
//!
//! 三个程序：`forward`（返回 stash）、`backward`（手写，只读 stash）、`optimizer`（每个 step 一次）。
//! 重计算策略只决定 stash 里放什么、backward 在哪里重跑 forward 的哪一段（[`RecomputePolicy`]）。
//!
//! 这一版没做的（原型里有）：
//! - 原型的 `backward_last`（一个 step 最后一个 micro-batch，梯度 reduce-scatter 与 backward 重叠）、optimizer 后的
//!   param all-gather、PP stage：Sim 的 DSL 还没有原型的 `start_async` / `wait`（跨区域的异步 stream）；DP1 时这些也不发射，
//!   所以只有一个 `backward` 程序，optimizer 不切分（DP1 的 distributed optimizer 就是普通 Adam）。
//!
//! 照原型的建模决策：
//! - embedding 和 lm_head 按 vocab 切分（每 rank vocab/tp 行）。embedding 之后的 all-reduce 是 Megatron 的 g，
//!   backward 恒等；qkv_proj、up_gate_proj、lm_head 之前是 f（forward 恒等），backward 是一次 TP all-reduce。
//! - 残差加法、rope、SwiGLU 及其 backward、embedding backward、cross entropy 用 `elementwise` 的字节占位，每处注释读写字节。
//! - vocab 并行 cross entropy 的三次 [tokens] fp32 小 all-reduce（max、sum、target logit）不计，原型也没有。
//! - 残差加法和 g 的 backward 是恒等，不发射 kernel；梯度在残差分叉处相加，用一次 elementwise。
//!
//! 批次：一个 micro-batch 是 sequence_count 条等长序列，用 [`training_micro_batch`] 构造成 `IterationBatch`
//! （token 数 = 条数 × 序列长度，请求数 = 条数，没有 prefill / decode 列表）。序列长度是 build 参数，进 attention 的 config。

use crate::unison::model::llama3_config::ModelCfg;
use crate::unison::model::llama3_config::DenseTpParallel;
use crate::common::Fabric;
use crate::timing::bridge::DType;
use crate::timing::kernels::{
    AllReduceSpec, ElementwiseSpec, FlashAttentionTrainBackwardSpec, FlashAttentionTrainForwardSpec, GemmDgradSpec, GemmWgradSpec,
    MultiTensorAdamSpec, MultiTensorL2normSpec, RmsNormBackwardSpec, RmsNormSpec, SingleGemmSpec,
};
use crate::timing::{BackendDefaults, BuildError, Dim, PerfApiBridge};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::compile::{CompiledProgram, LayerFolding};
use crate::unison::dsl::{self, program, Extent, Recording, Stash, Tensor};
use crate::unison::op::{self, AttentionHeads, CommunicationGroup, GemmOutput};

/// 部署：每个 kernel 的默认候选 backend。训练 kernel 的 backend 是契约占位（Python runner 还没写，profile.db 没有行），
/// 名字取它们在 Megatron 里实际调用的库。
fn backend_defaults() -> BackendDefaults {
    BackendDefaults::new()
        .kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["transformer_engine"])
        .kind_with_dtype::<GemmDgradSpec>(DType::Bf16, &["transformer_engine"])
        .kind_with_dtype::<GemmWgradSpec>(DType::Bf16, &["transformer_engine"])
        .kind::<RmsNormSpec>(&["transformer_engine"])
        .kind::<RmsNormBackwardSpec>(&["transformer_engine"])
        .kind::<FlashAttentionTrainForwardSpec>(&["transformer_engine"])
        .kind::<FlashAttentionTrainBackwardSpec>(&["transformer_engine"])
        .kind::<AllReduceSpec>(&["nccl"])
        .kind::<MultiTensorL2normSpec>(&["apex"])
        .kind::<MultiTensorAdamSpec>(&["apex"])
        .kind::<ElementwiseSpec>(&["triton"])
}

const TENSOR_PARALLEL_FABRIC: Fabric = Fabric::Nvlink;

/// 一个 micro-batch：sequence_count 条长 sequence_length 的序列。
pub fn training_micro_batch(sequence_count: u32, sequence_length: u32) -> IterationBatch {
    let token_count = sequence_count * sequence_length;
    IterationBatch {
        token_count,
        padded_token_count: token_count,
        request_count: sequence_count,
        ..Default::default()
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RecomputePolicy {
    /// 不重算。
    None,
    /// 不保存 MLP 激活函数（SwiGLU）的输出，backward 在 down_proj 之前重算（Megatron 的 CheckpointWithoutOutput）。
    MlpActivation,
    /// 每层只保存输入，backward 开头重跑整层 forward（Megatron full recompute）。
    FullLayer,
}

// ───────────────────────── 组件 ─────────────────────────

struct LinearBlock {
    name: String,
    weight: Tensor,
}

impl LinearBlock {
    /// weight 是每 rank 的 [out_features, in_features]：切分在调用方的 shape 里。
    fn new(prefix: &str, name: &str, out_features: Dim, in_features: Dim, dtype: DType) -> Self {
        LinearBlock { name: name.to_string(), weight: dsl::parameter(&format!("{prefix}{name}.weight"), vec![out_features, in_features], dtype) }
    }

    /// output = input · weightᵀ。
    fn forward(&self, input: Tensor) -> Tensor {
        op::gemm(&self.name, input, self.weight.transposed(), GemmOutput::New)
    }

    /// dgrad 读 weight；wgrad 读 forward 的输入，直接累加进 fp32 梯度缓冲（Megatron 的 gradient_accumulation_fusion）。
    /// 返回输入的梯度。
    fn backward(&self, input: Tensor, output_grad: Tensor) -> Tensor {
        let input_grad = op::gemm(&format!("{}.dgrad", self.name), output_grad, self.weight, GemmOutput::New);
        op::gemm(&format!("{}.wgrad", self.name), output_grad.transposed(), input,
            GemmOutput::AccumulateInto(dsl::parameter_gradient_buffer(self.weight)));
        input_grad
    }
}

struct NormBlock {
    name: String,
    weight: Tensor,
}

/// norm 的 backward 要读的 forward 张量。
#[derive(Clone, Stash)]
struct NormSaved {
    input: Tensor,
    rstd: Tensor,
}

impl NormBlock {
    fn new(prefix: &str, name: &str, hidden: Dim, dtype: DType) -> Self {
        NormBlock { name: name.to_string(), weight: dsl::parameter(&format!("{prefix}{name}.weight"), vec![hidden], dtype) }
    }

    fn forward(&self, input: Tensor) -> (Tensor, NormSaved) {
        let (output, rstd) = op::rms_norm_with_rstd(&self.name, input, self.weight);
        (output, NormSaved { input, rstd })
    }

    fn backward(&self, saved: &NormSaved, output_grad: Tensor) -> Tensor {
        op::rms_norm_backward(&format!("{}.backward", self.name), output_grad, saved.input, saved.rstd, self.weight,
            dsl::parameter_gradient_buffer(self.weight))
    }
}

/// 两个同 shape 的 [rows, hidden] bf16 张量相加（forward 的残差加法、backward 在残差分叉处的梯度相加）。
/// 字节占位：每行读 2·hidden·2、写 hidden·2。
fn add(name: &str, first: Tensor, second: Tensor) -> Tensor {
    dsl::expect_shape(name, second, &first.shape());
    let hidden = first.last_dim();
    op::elementwise(name, &[first, second], vec![hidden], DType::Bf16)
}

// ───────────────────────── 层 ─────────────────────────

struct TrainLayerBlock {
    input_norm: NormBlock,
    qkv_proj: LinearBlock,
    o_proj: LinearBlock,
    post_norm: NormBlock,
    up_gate_proj: LinearBlock,
    down_proj: LinearBlock,
    heads: AttentionHeads,
    intermediate: Dim,
    sequence_length: u32,
    tensor_parallel: CommunicationGroup,
}

/// backward 要读的 forward 张量。
#[derive(Clone, Stash)]
struct LayerSaved {
    input_norm: NormSaved,
    /// qkv_proj 的输入（f 的输出，与 input_norm 的输出同一块存储）。
    attention_input: Tensor,
    rotated_query: Tensor,
    rotated_key: Tensor,
    /// qkv 输出的 value 段：整块 qkv 存储因此留到 backward。
    value: Tensor,
    attention_output: Tensor,
    logsumexp: Tensor,
    post_norm: NormSaved,
    mlp_input: Tensor,
    gate_up: Tensor,
    /// None：backward 重算。
    activated: Option<Tensor>,
}

/// 一层交给 backward 的东西：重计算策略的全部体现。
#[derive(Clone, Stash)]
enum LayerStash {
    Saved(LayerSaved),
    InputOnly(Tensor),
}

impl TrainLayerBlock {
    fn new(layer: usize, model: &ModelCfg, tensor_parallel_size: &Dim, tensor_parallel: CommunicationGroup, sequence_length: u32) -> Self {
        let tp_size = tensor_parallel_size.get();
        assert!(model.num_qo_heads.get() % tp_size == 0, "num_qo_heads {} 不能被 tp {tp_size} 整除", model.num_qo_heads);
        assert!(model.num_kv_heads.get() % tp_size == 0, "num_kv_heads {} 不能被 tp {tp_size} 整除", model.num_kv_heads);
        assert!(model.intermediate.get() % tp_size == 0, "intermediate {} 不能被 tp {tp_size} 整除", model.intermediate);
        // 列并行的 qkv_proj、up_gate_proj：每 rank 拿 1/tp 的头和 intermediate；行并行的 o_proj、down_proj：输入是这一份。
        let query_heads = model.num_qo_heads.clone() / tensor_parallel_size.clone();
        let kv_heads = model.num_kv_heads.clone() / tensor_parallel_size.clone();
        let head_dim = model.head_dim.clone();
        let intermediate = model.intermediate.clone() / tensor_parallel_size.clone();
        let query_width = query_heads.clone() * head_dim.clone();
        let kv_width = kv_heads.clone() * head_dim.clone();
        let hidden = model.hidden.clone();
        let prefix = format!("layers.{layer}.");
        TrainLayerBlock {
            input_norm: NormBlock::new(&prefix, "input_norm", hidden.clone(), model.dtype),
            qkv_proj: LinearBlock::new(&prefix, "qkv_proj", query_width.clone() + 2 * kv_width, hidden.clone(), model.dtype),
            o_proj: LinearBlock::new(&prefix, "o_proj", hidden.clone(), query_width, model.dtype),
            post_norm: NormBlock::new(&prefix, "post_norm", hidden.clone(), model.dtype),
            up_gate_proj: LinearBlock::new(&prefix, "up_gate_proj", 2 * intermediate.clone(), hidden.clone(), model.dtype),
            down_proj: LinearBlock::new(&prefix, "down_proj", hidden, intermediate.clone(), model.dtype),
            heads: AttentionHeads { query_heads, kv_heads, head_dim },
            intermediate,
            sequence_length,
            tensor_parallel,
        }
    }

    fn parameters(&self) -> Vec<Tensor> {
        vec![self.input_norm.weight, self.qkv_proj.weight, self.o_proj.weight, self.post_norm.weight, self.up_gate_proj.weight, self.down_proj.weight]
    }

    fn forward(&self, layer_input: Tensor) -> (Tensor, LayerSaved) {
        let query_width = self.heads.query_heads.clone() * self.heads.head_dim.clone();
        let kv_width = self.heads.kv_heads.clone() * self.heads.head_dim.clone();

        // attention
        let (normed, input_norm) = self.input_norm.forward(layer_input);
        let attention_input = op::copy_to_tensor_parallel_region("attention_tp_enter", normed);
        let qkv = self.qkv_proj.forward(attention_input);
        dsl::define_parts(qkv, &[("query", query_width.clone()), ("key", kv_width.clone()), ("value", kv_width.clone())]);
        let (query, key, value) = (dsl::part(qkv, "query"), dsl::part(qkv, "key"), dsl::part(qkv, "value"));
        // rope 字节占位：每行读 query、key 各一行（(query_width + kv_width)·2），写打包的 [query | key] 一行（同样字节）；cos/sin 表不计。
        let rotated = op::elementwise("rope", &[query, key], vec![query_width.clone() + kv_width.clone()], DType::Bf16);
        dsl::define_parts(rotated, &[("query", query_width), ("key", kv_width)]);
        let (rotated_query, rotated_key) = (dsl::part(rotated, "query"), dsl::part(rotated, "key"));
        let (attention_output, logsumexp) = op::flash_attention_train_forward("core_attention", rotated_query, rotated_key, value,
            &self.heads, self.sequence_length);
        let attention_partial = self.o_proj.forward(attention_output);
        let attention_reduced = op::all_reduce("attention_all_reduce", attention_partial, self.tensor_parallel);
        let after_attention = add("attention_residual_add", layer_input, attention_reduced);

        // MLP
        let (normed, post_norm) = self.post_norm.forward(after_attention);
        let mlp_input = op::copy_to_tensor_parallel_region("mlp_tp_enter", normed);
        let gate_up = self.up_gate_proj.forward(mlp_input);
        // SwiGLU 字节占位：每行读 2·intermediate·2、写 intermediate·2（op::swiglu）。
        let activated = op::swiglu("activation", gate_up, self.intermediate.clone());
        let mlp_partial = self.down_proj.forward(activated);
        let mlp_reduced = op::all_reduce("mlp_all_reduce", mlp_partial, self.tensor_parallel);
        let output = add("mlp_residual_add", after_attention, mlp_reduced);

        let saved = LayerSaved {
            input_norm, attention_input, rotated_query, rotated_key, value, attention_output, logsumexp,
            post_norm, mlp_input, gate_up, activated: Some(activated),
        };
        (output, saved)
    }

    /// 重计算策略：forward 之后交给 backward 什么。
    fn stash(saved: LayerSaved, layer_input: Tensor, policy: RecomputePolicy) -> LayerStash {
        match policy {
            RecomputePolicy::None => LayerStash::Saved(saved),
            RecomputePolicy::MlpActivation => LayerStash::Saved(LayerSaved { activated: None, ..saved }),
            RecomputePolicy::FullLayer => LayerStash::InputOnly(layer_input),
        }
    }

    /// 返回层输入的梯度。
    fn backward(&self, stash: &LayerStash, output_grad: Tensor) -> Tensor {
        let saved = match stash {
            LayerStash::Saved(saved) => saved.clone(),
            // 重跑整层 forward（含两次 all-reduce 和两次残差加法）。
            LayerStash::InputOnly(layer_input) => self.forward(*layer_input).1,
        };

        // MLP。残差加法和 g（mlp_all_reduce）的 backward 是恒等，不发射 kernel。
        let activated = match saved.activated {
            Some(activated) => activated,
            None => op::swiglu("activation", saved.gate_up, self.intermediate.clone()), // 重算
        };
        let activated_grad = self.down_proj.backward(activated, output_grad);
        // SwiGLU backward 字节占位：每行读 activated 的梯度（intermediate·2）和 for ward 的 gate_up（2·intermediate·2），
        // 写 gate_up 的梯度（2·intermediate·2）。
        let gate_up_grad = op::elementwise("activation.backward", &[activated_grad, saved.gate_up], vec![2 * self.intermediate.clone()], DType::Bf16);
        let mlp_input_grad = self.up_gate_proj.backward(saved.mlp_input, gate_up_grad);
        let normed_grad = op::all_reduce("mlp_tp_enter.backward", mlp_input_grad, self.tensor_parallel); // f 的 backward
        let post_norm_input_grad = self.post_norm.backward(&saved.post_norm, normed_grad);
        let after_attention_grad = add("residual_grad_add.mlp", output_grad, post_norm_input_grad);

        // attention
        let attention_grad = self.o_proj.backward(saved.attention_output, after_attention_grad);
        let qkv_grad = op::flash_attention_train_backward("core_attention.backward", attention_grad,
            saved.rotated_query, saved.rotated_key, saved.value, saved.attention_output, saved.logsumexp, &self.heads, self.sequence_length);
        // rope backward 字节占位：原地读写 query、key 两段（每行 (query_width + kv_width)·2 读、同样字节写）。
        let qkv_grad = op::rope_backward("rope.backward", qkv_grad, &["query", "key"]);
        let attention_input_grad = self.qkv_proj.backward(saved.attention_input, qkv_grad);
        let normed_grad = op::all_reduce("attention_tp_enter.backward", attention_input_grad, self.tensor_parallel); // f 的 backward
        let input_norm_input_grad = self.input_norm.backward(&saved.input_norm, normed_grad);
        add("residual_grad_add.attention", after_attention_grad, input_norm_input_grad)
    }
}

// ───────────────────────── 模型 ─────────────────────────

#[derive(Clone, Stash)]
struct HeadSaved {
    final_norm: NormSaved,
    lm_head_input: Tensor,
    softmax: Tensor,
    labels: Tensor,
}

/// forward 交给 backward 的全部东西（输出端口 "stash"）。
#[derive(Clone, Stash)]
pub struct ModelStash {
    token_ids: Tensor,
    /// 按层顺序，第 i 个是第 i 层的。
    layers: Vec<LayerStash>,
    head: HeadSaved,
}

impl ModelStash {
    /// 第 layer 层交给 backward 的张量。
    pub fn layer_value_ids(&self, layer: usize) -> Vec<Tensor> {
        self.layers[layer].tensor_ids()
    }
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }
}

struct Llama3DenseTpTrain {
    embedding: Tensor,
    layers: Vec<TrainLayerBlock>,
    final_norm: NormBlock,
    lm_head: LinearBlock,
    policy: RecomputePolicy,
    tensor_parallel: CommunicationGroup,
}

impl Llama3DenseTpTrain {
    fn new(model: &ModelCfg, tp_size: u16, sequence_length: u32, policy: RecomputePolicy) -> Self {
        let tensor_parallel_size = Dim::param("tp", u32::from(tp_size));
        let tensor_parallel = CommunicationGroup { rank_count: u32::from(tp_size), fabric: TENSOR_PARALLEL_FABRIC };
        assert!(model.vocab.get() % u32::from(tp_size) == 0, "vocab {} 不能被 tp {tp_size} 整除", model.vocab);
        // vocab 并行：embedding 和 lm_head 每 rank 拿 vocab/tp 行。
        let vocab = model.vocab.clone() / tensor_parallel_size.clone();
        Llama3DenseTpTrain {
            embedding: dsl::parameter("embedding.weight", vec![vocab.clone(), model.hidden.clone()], model.dtype),
            layers: (0..model.num_layers as usize)
                .map(|layer| TrainLayerBlock::new(layer, model, &tensor_parallel_size, tensor_parallel, sequence_length))
                .collect(),
            final_norm: NormBlock::new("", "final_norm", model.hidden.clone(), model.dtype),
            lm_head: LinearBlock::new("", "lm_head", vocab, model.hidden.clone(), model.dtype),
            policy,
            tensor_parallel,
        }
    }

    /// 全部参数：embedding、各层、final_norm、lm_head。
    fn parameters(&self) -> Vec<Tensor> {
        let mut parameters = vec![self.embedding];
        parameters.extend(self.layers.iter().flat_map(TrainLayerBlock::parameters));
        parameters.extend([self.final_norm.weight, self.lm_head.weight]);
        parameters
    }

    #[program("forward")]
    fn forward(&self) -> ModelStash {
        // Sim 的 DType 没有整数 32 位；token id 和 label 借 Fp32 表示每个 4 字节。
        let token_ids = dsl::input_port("token_ids", vec![Extent::BatchRows(RowCountSource::Tokens)], DType::Fp32, false);
        // embedding 字节占位：每 token 读表的一行 hidden·2、写 hidden·2（op::embedding）。
        let embedded = op::embedding("embedding", token_ids, self.embedding);
        let mut hidden = op::all_reduce("embedding_all_reduce", embedded, self.tensor_parallel);

        let mut layers = Vec::new();
        for (index, layer) in self.layers.iter().enumerate() {
            let (output, saved) = dsl::in_layer(index, || layer.forward(hidden));
            layers.push(TrainLayerBlock::stash(saved, hidden, self.policy));
            hidden = output;
        }

        let labels = dsl::input_port("labels", vec![Extent::BatchRows(RowCountSource::Tokens)], DType::Fp32, false);
        let (normed, final_norm) = self.final_norm.forward(hidden);
        let lm_head_input = op::copy_to_tensor_parallel_region("lm_head_tp_enter", normed);
        let logits = self.lm_head.forward(lm_head_input);
        let (loss, softmax) = op::cross_entropy("cross_entropy", logits, labels);
        dsl::output_port("loss", vec![loss]);

        let stash = ModelStash { token_ids, layers, head: HeadSaved { final_norm, lm_head_input, softmax, labels } };
        dsl::output_port("stash", stash.tensor_ids());
        stash
    }

    /// 一个 micro-batch 的 backward：梯度累加进 fp32 梯度缓冲。
    #[program("backward")]
    fn backward(&self, stash: &ModelStash) {
        let head = &stash.head;
        let loss_grad = dsl::input_port("loss_grad", vec![Extent::BatchRows(RowCountSource::Tokens)], DType::Fp32, true);
        let logits_grad = op::cross_entropy_backward("cross_entropy.backward", loss_grad, head.softmax, head.labels);
        let lm_head_input_grad = self.lm_head.backward(head.lm_head_input, logits_grad);
        let normed_grad = op::all_reduce("lm_head_tp_enter.backward", lm_head_input_grad, self.tensor_parallel); // f 的 backward
        let mut grad = self.final_norm.backward(&head.final_norm, normed_grad);

        for (index, (layer, layer_stash)) in self.layers.iter().zip(&stash.layers).enumerate().rev() {
            grad = dsl::in_layer(index, || layer.backward(layer_stash, grad));
        }

        // embedding_all_reduce 是 g，backward 恒等。embedding backward 字节占位：每 token 读梯度 hidden·2 和
        // 梯度缓冲 hidden·4，写缓冲 hidden·4（op::embedding_backward）。
        op::embedding_backward("embedding.backward", grad, stash.token_ids, dsl::parameter_gradient_buffer(self.embedding));
    }
}

// ───────────────────────── optimizer ─────────────────────────

/// Adam（DP1：Megatron 的 distributed optimizer 不切分，就是普通 Adam）。optimizer 状态 fp32 master、exp_avg、
/// exp_avg_sq 各一块，元素数 = 这个 rank 的全部参数。
struct AdamOptimizerBlock {
    parameters: Vec<Tensor>,
    /// master、exp_avg、exp_avg_sq。
    optimizer_states: Vec<Tensor>,
    tensor_parallel: CommunicationGroup,
}

impl AdamOptimizerBlock {
    fn new(model: &Llama3DenseTpTrain) -> Self {
        let parameters = model.parameters();
        let elements: u64 = parameters.iter().map(|parameter| parameter.element_count()).sum();
        let elements = u32::try_from(elements).unwrap_or_else(|_| panic!("每 rank {elements} 个参数超过 Dim（u32）的范围"));
        let optimizer_states = ["master", "exp_avg", "exp_avg_sq"].iter()
            .map(|name| dsl::optimizer_state(&format!("optimizer.{name}"), Dim::lit(elements)))
            .collect();
        AdamOptimizerBlock { parameters, optimizer_states, tensor_parallel: model.tensor_parallel }
    }

    /// 每个 step 一次，在所有 micro-batch 的 backward 之后。
    #[program("optimizer")]
    fn step(&self) {
        let local_norm = op::multi_tensor_l2norm("grad_norm", &self.parameters);
        // 全局范数：DP1、PP1 时跨的就是 TP 组。
        let norm = op::all_reduce_fixed_shape("grad_norm_all_reduce", local_norm, self.tensor_parallel);
        op::multi_tensor_adam("adam", &self.parameters, &self.optimizer_states, norm);
    }
}

// ───────────────────────── 接到 Sim ─────────────────────────

/// 编译好的训练模型：三个程序和录制结果（给 `unison::report` 做检查和内存账）。
pub struct UnisonLlama3DenseTpTrainModel {
    pub name: String,
    pub tp_size: u16,
    pub sequence_length: u32,
    pub recompute_policy: RecomputePolicy,
    recording: Recording,
    stash: ModelStash,
    forward: CompiledProgram,
    backward: CompiledProgram,
    optimizer: CompiledProgram,
}

#[allow(clippy::too_many_arguments)]
pub fn build(model_name: String, model: &ModelCfg, parallel: &DenseTpParallel, sequence_length: u32, recompute_policy: RecomputePolicy,
    folding: LayerFolding, bridge: &PerfApiBridge) -> Result<UnisonLlama3DenseTpTrainModel, BuildError> {
    let mut recorded_stash = None;
    let recording = dsl::record(&parallel.gpu_name, || {
        let train_model = Llama3DenseTpTrain::new(model, parallel.tp_size, sequence_length, recompute_policy);
        let optimizer = AdamOptimizerBlock::new(&train_model);
        let stash = train_model.forward();
        train_model.backward(&stash);
        optimizer.step();
        recorded_stash = Some(stash);
    });
    let backend_defaults = backend_defaults();
    let forward = CompiledProgram::build(&recording, "forward", &model_name, folding, &backend_defaults, bridge)?;
    let backward = CompiledProgram::build(&recording, "backward", &model_name, folding, &backend_defaults, bridge)?;
    let optimizer = CompiledProgram::build(&recording, "optimizer", &model_name, folding, &backend_defaults, bridge)?;
    Ok(UnisonLlama3DenseTpTrainModel {
        name: model_name,
        tp_size: parallel.tp_size,
        sequence_length,
        recompute_policy,
        recording,
        stash: recorded_stash.expect("forward 返回了 stash"),
        forward,
        backward,
        optimizer,
    })
}

impl UnisonLlama3DenseTpTrainModel {
    pub fn forward_program(&self) -> &CompiledProgram {
        &self.forward
    }
    pub fn backward_program(&self) -> &CompiledProgram {
        &self.backward
    }
    pub fn optimizer_program(&self) -> &CompiledProgram {
        &self.optimizer
    }
    pub fn recording(&self) -> &Recording {
        &self.recording
    }
    pub fn stash(&self) -> &ModelStash {
        &self.stash
    }
    /// 这个模型的一个 micro-batch。
    pub fn micro_batch(&self, sequence_count: u32) -> IterationBatch {
        training_micro_batch(sequence_count, self.sequence_length)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timing::{CostNode, CostTree};
    use crate::unison::report;
    use std::collections::BTreeMap;

    const GPU: &str = "NVIDIA H200";
    const SEQUENCE_LENGTH: u32 = 4096;
    const POLICIES: [RecomputePolicy; 3] = [RecomputePolicy::None, RecomputePolicy::MlpActivation, RecomputePolicy::FullLayer];

    fn build_with(policy: RecomputePolicy, bridge: &PerfApiBridge) -> UnisonLlama3DenseTpTrainModel {
        let parallel = DenseTpParallel { tp_size: 2, gpu_name: GPU.to_string() };
        build("llama_train".to_string(), &ModelCfg::llama3_8b(), &parallel, SEQUENCE_LENGTH, policy, LayerFolding::AllIdentical, bridge).unwrap()
    }

    #[test]
    fn the_kernels_of_a_step_are_listed() {
        let (_, runs) = crate::unison::listing::collect(None, Default::default(), || {
            let model = build_with(RecomputePolicy::FullLayer, &PerfApiBridge::structure_only());
            let batch = model.micro_batch(1);
            [&model.forward, &model.backward, &model.optimizer].map(|program| program.eval(&batch, &mut Vec::new(), &mut Vec::new()))
        });
        crate::unison::listing::assert_lists(&runs, &["forward", "backward", "optimizer"]);
    }

    /// 每个 slot 在一次执行里算几次：外层所有 Scale 的乘积。
    fn slot_multipliers(tree: &CostTree) -> Vec<u32> {
        fn walk(node: &CostNode, factor: u32, multipliers: &mut Vec<u32>) {
            match node {
                CostNode::Leaf(slot) => multipliers[*slot] = factor,
                CostNode::Sum(children) | CostNode::Max { children, .. } | CostNode::Parallel { children, .. } => {
                    children.iter().for_each(|child| walk(child, factor, multipliers))
                }
                CostNode::Scale { n, child } => walk(child, factor * n, multipliers),
                CostNode::Labeled { child, .. } => walk(child, factor, multipliers),
            }
        }
        let mut multipliers = vec![0; tree.n_slots()];
        walk(&tree.root, 1, &mut multipliers);
        multipliers
    }

    /// 每个 L1 kind 的 (slot 数, 乘上 Scale 后的执行次数)。
    fn kind_counts(tree: &CostTree) -> BTreeMap<String, (u32, u32)> {
        let mut counts = BTreeMap::new();
        for (slot, multiplier) in tree.slots.iter().zip(slot_multipliers(tree)) {
            let entry = counts.entry(slot.kind.to_string()).or_insert((0, 0));
            entry.0 += 1;
            entry.1 += multiplier;
        }
        counts
    }

    fn expected(entries: &[(&str, u32, u32)]) -> BTreeMap<String, (u32, u32)> {
        entries.iter().map(|(kind, slots, executions)| (kind.to_string(), (*slots, *executions))).collect()
    }

    // 期望值推导（Llama-3-8B，32 层，全部层折叠成一个 Scale{32}，所以每层的调用只铸一个 slot、执行 32 次）。
    //
    // forward，层外：embedding（elementwise）、embedding_all_reduce、final_norm（rms_norm）、lm_head（single_gemm）、
    //   cross_entropy（elementwise）；f 是恒等调用，不进 cost tree。
    // forward，每层：rms_norm ×2（input_norm、post_norm）；single_gemm ×4（qkv、o、up_gate、down）；
    //   elementwise ×4（rope、两次残差加法、SwiGLU）；flash_attention_train_forward ×1；all_reduce ×2。共 13 个。
    const FORWARD: [(&str, u32, u32); 5] = [
        ("all_reduce", 2 + 1, 2 * 32 + 1),
        ("elementwise", 4 + 2, 4 * 32 + 2),
        ("flash_attention_train_forward", 1, 32),
        ("rms_norm", 2 + 1, 2 * 32 + 1),
        ("single_gemm", 4 + 1, 4 * 32 + 1),
    ];

    // backward（None），层外：cross_entropy.backward（elementwise）、lm_head dgrad / wgrad、lm_head_tp_enter.backward
    //   （all_reduce）、final_norm.backward；层后 embedding.backward（elementwise）。
    // backward，每层：gemm_dgrad ×4、gemm_wgrad ×4（四个 linear）；elementwise ×4（SwiGLU backward、rope backward、两次梯度相加）；
    //   all_reduce ×2（两个 f 的 backward）；rms_norm_backward ×2；flash_attention_train_backward ×1。共 17 个。
    fn backward_expected(policy: RecomputePolicy) -> BTreeMap<String, (u32, u32)> {
        let mut entries = vec![
            ("all_reduce", 2 + 1, 2 * 32 + 1),
            ("elementwise", 4 + 2, 4 * 32 + 2),
            ("flash_attention_train_backward", 1, 32),
            ("gemm_dgrad", 4 + 1, 4 * 32 + 1),
            ("gemm_wgrad", 4 + 1, 4 * 32 + 1),
            ("rms_norm_backward", 2 + 1, 2 * 32 + 1),
        ];
        match policy {
            RecomputePolicy::None => {}
            // 多一次 SwiGLU 重算：每层多一个 elementwise。
            RecomputePolicy::MlpActivation => entries[1] = ("elementwise", 5 + 2, 5 * 32 + 2),
            // 每层开头重跑整层 forward：多 forward 每层的 13 个调用（all_reduce +2、elementwise +4、rms_norm 2、
            // single_gemm 4、flash_attention_train_forward 1）。
            RecomputePolicy::FullLayer => {
                entries[0] = ("all_reduce", 4 + 1, 4 * 32 + 1);
                entries[1] = ("elementwise", 8 + 2, 8 * 32 + 2);
                entries.extend([("flash_attention_train_forward", 1, 32), ("rms_norm", 2, 2 * 32), ("single_gemm", 4, 4 * 32)]);
            }
        }
        expected(&entries)
    }

    // optimizer：grad_norm（multi_tensor_l2norm）、grad_norm_all_reduce（TP2，all_reduce）、adam（multi_tensor_adam）。
    const OPTIMIZER: [(&str, u32, u32); 3] = [("all_reduce", 1, 1), ("multi_tensor_adam", 1, 1), ("multi_tensor_l2norm", 1, 1)];

    #[test]
    fn slot_counts_per_kind() {
        let bridge = PerfApiBridge::structure_only();
        for policy in POLICIES {
            let model = build_with(policy, &bridge);
            assert_eq!(kind_counts(model.forward_program().tree()), expected(&FORWARD), "{policy:?} forward");
            assert_eq!(kind_counts(model.backward_program().tree()), backward_expected(policy), "{policy:?} backward");
            assert_eq!(kind_counts(model.optimizer_program().tree()), expected(&OPTIMIZER), "{policy:?} optimizer");
            // 层外 5 个 + 每层 13 个；backward 层外 6 个 + 每层 17 / 18 / 30 个；optimizer 3 个。
            let backward_layer_slots = match policy { RecomputePolicy::None => 17, RecomputePolicy::MlpActivation => 18, RecomputePolicy::FullLayer => 30 };
            assert_eq!(model.forward_program().n_slots(), 5 + 13, "{policy:?} forward slot 数");
            assert_eq!(model.backward_program().n_slots(), 6 + backward_layer_slots, "{policy:?} backward slot 数");
            assert_eq!(model.optimizer_program().n_slots(), 3, "{policy:?} optimizer slot 数");
        }
    }

    #[test]
    fn consistency_checks_pass() {
        let bridge = PerfApiBridge::structure_only();
        for policy in POLICIES {
            let model = build_with(policy, &bridge);
            let result = report::check(model.recording());
            assert!(result.errors.is_empty(), "{policy:?} 错误：{:#?}", result.errors);
            assert!(result.warnings.is_empty(), "{policy:?} 警告：{:#?}", result.warnings);
        }
    }

    // 每 rank 的参数（TP2）：
    //   embedding、lm_head 各 (128256/2)·4096 = 64128·4096 = 262,668,288；final_norm 4096。
    //   每层：qkv_proj (16 + 2·4)·128·4096 = 3072·4096 = 12,582,912；o_proj 4096·2048 = 8,388,608；
    //         up_gate_proj 2·7168·4096 = 58,720,256；down_proj 4096·7168 = 29,360,128；两个 norm 2·4096 = 8,192。
    //         合计 109,060,096。
    //   全部：32·109,060,096 + 2·262,668,288 + 4,096 = 3,489,923,072 + 525,336,576 + 4,096 = 4,015,263,744。
    const PARAMETERS_PER_RANK: u64 = 4_015_263_744;

    #[test]
    fn resident_memory_matches_hand_count() {
        let bridge = PerfApiBridge::structure_only();
        let model = build_with(RecomputePolicy::None, &bridge);
        let recording = model.recording();
        let programs: Vec<usize> = ["forward", "backward", "optimizer"].iter().map(|name| recording.program_index(name)).collect();
        assert_eq!(report::parameter_count(recording, &[recording.program_index("forward")]), PARAMETERS_PER_RANK);
        let [parameters, gradients, optimizer_states] = report::resident_bytes(recording, &programs);
        assert_eq!(parameters, PARAMETERS_PER_RANK * 2, "bf16 参数");
        assert_eq!(gradients, PARAMETERS_PER_RANK * 4, "fp32 梯度缓冲");
        assert_eq!(optimizer_states, PARAMETERS_PER_RANK * 3 * 4, "fp32 master + exp_avg + exp_avg_sq");
    }

    #[test]
    fn activation_memory_follows_policy() {
        let bridge = PerfApiBridge::structure_only();
        let batch = training_micro_batch(1, SEQUENCE_LENGTH);
        let tokens = u64::from(batch.token_count);
        let mut stash_bytes = Vec::new();
        let mut forward_peaks = Vec::new();
        let mut layer_stash_bytes = Vec::new();
        for policy in POLICIES {
            let model = build_with(policy, &bridge);
            let recording = model.recording();
            let stash = model.stash();
            stash_bytes.push(report::storage_bytes(recording, &stash.tensor_ids(), &batch).unwrap());
            forward_peaks.push(report::program_memory(recording, recording.program_index("forward"), &batch).peak);
            layer_stash_bytes.push(report::storage_bytes(recording, &stash.layer_value_ids(5), &batch).unwrap());
            let backward = report::program_memory(recording, recording.program_index("backward"), &batch);
            println!("{policy:?}：每层 stash {:.2} MiB，整个 stash {:.0} MiB，forward 峰值 {:.0} MiB，backward 峰值 {:.0} MiB（在 {}；{}）",
                report::mib(*layer_stash_bytes.last().unwrap()), report::mib(*stash_bytes.last().unwrap()),
                report::mib(*forward_peaks.last().unwrap()), report::mib(backward.peak), report::describe_call(recording, backward.peak_call),
                backward.accuracy);
        }
        // 少存的越多，stash 和 forward 峰值越小：None > MlpActivation > FullLayer。
        assert!(stash_bytes[0] > stash_bytes[1] && stash_bytes[1] > stash_bytes[2], "stash {stash_bytes:?}");
        assert!(forward_peaks[0] > forward_peaks[1] && forward_peaks[1] > forward_peaks[2], "forward 峰值 {forward_peaks:?}");
        // MlpActivation 每层少存 SwiGLU 的输出 [tokens, 7168] bf16。
        assert_eq!(layer_stash_bytes[0] - layer_stash_bytes[1], tokens * 7168 * 2);
        // FullLayer 每层只存层输入 [tokens, 4096] bf16。
        assert_eq!(layer_stash_bytes[2], tokens * 4096 * 2);
        // None 每层：layer_input、normed、after_attention、mlp_input 各 [tokens, 4096]·2（normed 和 attention_input 同存储，
        // mlp_input 是 post_norm 输出的别名，与 post_norm.input = after_attention 不同）；两个 rstd [tokens]·4；
        // qkv [tokens, 3072]·2；rotated [tokens, 2048 + 512]·2；attention_output [tokens, 2048]·2；logsumexp [tokens, 16]·4；
        // gate_up [tokens, 14336]·2；activated [tokens, 7168]·2。
        let expected_none = tokens * (4 * 4096 * 2 + 2 * 4 + 3072 * 2 + 2560 * 2 + 2048 * 2 + 16 * 4 + 14336 * 2 + 7168 * 2);
        assert_eq!(layer_stash_bytes[0], expected_none);
    }

    #[test]
    fn memory_timeline_is_reliable_for_sequential_programs() {
        let bridge = PerfApiBridge::structure_only();
        let batch = training_micro_batch(1, SEQUENCE_LENGTH);
        for policy in POLICIES {
            let model = build_with(policy, &bridge);
            let recording = model.recording();
            for program in ["forward", "backward", "optimizer"] {
                let memory = report::program_memory(recording, recording.program_index(program), &batch);
                assert_eq!(memory.accuracy, report::MemoryAccuracy::Reliable, "{policy:?} {program}：{}", memory.accuracy);
            }
        }
    }

    /// 打印这个模型在 profile.db 里缺的行：Python 侧的待办清单。三种策略的三个程序合起来覆盖所有用到的 kernel。
    /// 整个程序一起编译时，第一个 Python 侧没注册的 (kind, backend) 就会让 build 报错，所以这里把每个不同的 op
    /// （按折叠键去重）单独 build：Python 已注册的进 dry-run 报告（缺多少行），没注册的单列出来。
    #[test]
    #[ignore = "需要 Python perf_api（读 profile.db）：PYTHONPATH=<worktree> cargo test --lib unison -- --ignored"]
    fn dry_run_lists_missing_profile_rows() {
        let structure_bridge = PerfApiBridge::structure_only();
        let bridge = PerfApiBridge::new().unwrap();
        bridge.enable_dry_run();
        let mut seen_fold_keys = std::collections::BTreeSet::new();
        let mut unregistered = Vec::new();
        let backend_defaults = backend_defaults();
        for policy in POLICIES {
            let model = build_with(policy, &structure_bridge);
            for call in &model.recording().calls {
                let Some(op_description) = &call.op_description else { continue };
                if !seen_fold_keys.insert(op_description.fold_key()) {
                    continue;
                }
                let program = &model.recording().programs[call.program_index].name;
                if let Err(error) = op_description.build(format!("llama_train.{}", call.name), &call.name, &backend_defaults, &bridge) {
                    unregistered.push(format!("  {program:<9} {:<40} {error}", call.name));
                }
            }
        }
        let report = bridge.take_dry_run_report();
        println!("Llama-3-8B TP2 训练（序列长度 {SEQUENCE_LENGTH}），{} 个不同的 op：", seen_fold_keys.len());
        println!("Python 已注册、profile.db 缺行的（{} 个）：", report.len());
        for row in &report {
            println!("{row}");
        }
        println!("Python 侧没有注册 profiler spec 的（{} 个）：", unregistered.len());
        for line in &unregistered {
            println!("{line}");
        }
    }
}
