//! Llama-3 dense training with Megatron TP (DP1, PP1, one stage), as one rank sees it.
//!
//! Three programs: `forward` (returns the stash), `backward` (hand-written, reads only the stash), `optimizer` (once per step).
//! The recompute policy only decides what goes into the stash and where backward reruns part of forward ([`RecomputePolicy`]).
//!
//! Not modeled: gradient reduce-scatter overlapping backward in the last micro-batch of a step, the parameter all-gather after the
//! optimizer, and PP stages. With DP1 and PP1 none of these launch, so there is one `backward` program and the optimizer is not sharded (at
//! DP1 the distributed optimizer is plain Adam).
//!
//! Modeling decisions:
//! - embedding and lm_head are split by vocab (vocab/tp rows per rank). The all-reduce after the embedding is Megatron's g, whose backward
//!   is the identity; qkv_proj, up_gate_proj and lm_head follow f (identity in forward), whose backward is one TP all-reduce.
//! - rope, SwiGLU and its backward, the embedding backward, cross entropy and residual adds are `elementwise` byte placeholders.
//! - The three small [tokens] fp32 all-reduces (max, sum, target logit) of vocab-parallel cross entropy are not priced.
//! - The backward of residual adds and of g is the identity and launches nothing; gradient sums at residual forks are one elementwise.
//!
//! Batch: a micro-batch is sequence_count sequences of equal length, built by [`training_micro_batch`] as an `IterationBatch` (tokens =
//! sequences × sequence length, requests = sequences, no prefill / decode lists). The sequence length is a build argument and goes into
//! the attention config.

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

/// Default candidate backends of this deployment. The training backends are placeholders (no Python runner, no rows in profile.db), named
/// after the libraries Megatron calls for them.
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

/// One micro-batch: sequence_count sequences of length sequence_length.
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
    /// No recompute.
    None,
    /// Do not save the MLP activation (SwiGLU) output; backward recomputes it before down_proj (Megatron's CheckpointWithoutOutput).
    MlpActivation,
    /// Save only each layer's input; backward first reruns the whole layer's forward (Megatron full recompute).
    FullLayer,
}

// ───────────────────────── Components ─────────────────────────

struct LinearBlock {
    name: String,
    weight: Tensor,
}

impl LinearBlock {
    /// weight is this rank's [out_features, in_features]: the caller's shape is already split.
    fn new(prefix: &str, name: &str, out_features: Dim, in_features: Dim, dtype: DType) -> Self {
        LinearBlock { name: name.to_string(), weight: dsl::parameter(&format!("{prefix}{name}.weight"), vec![out_features, in_features], dtype) }
    }

    /// output = input · weightᵀ.
    fn forward(&self, input: Tensor) -> Tensor {
        op::gemm(&self.name, input, self.weight.transposed(), GemmOutput::New)
    }

    /// dgrad reads weight; wgrad reads the forward input and accumulates straight into the fp32 gradient buffer (Megatron's
    /// gradient_accumulation_fusion). Returns the input gradient.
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

/// Forward tensors that the norm's backward reads.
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

/// Sum of two [rows, hidden] bf16 tensors (forward residual adds, and gradients meeting at a residual fork in backward).
/// Byte placeholder: per row reads 2·hidden·2, writes hidden·2.
fn add(name: &str, first: Tensor, second: Tensor) -> Tensor {
    dsl::expect_shape(name, second, &first.shape());
    let hidden = first.last_dim();
    op::elementwise(name, &[first, second], vec![hidden], DType::Bf16)
}

// ───────────────────────── Layer ─────────────────────────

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

/// Forward tensors that backward reads.
#[derive(Clone, Stash)]
struct LayerSaved {
    input_norm: NormSaved,
    /// Input of qkv_proj (output of f, same storage as input_norm's output).
    attention_input: Tensor,
    rotated_query: Tensor,
    rotated_key: Tensor,
    /// The value part of the qkv output: it keeps the whole qkv storage until backward.
    value: Tensor,
    attention_output: Tensor,
    logsumexp: Tensor,
    post_norm: NormSaved,
    mlp_input: Tensor,
    gate_up: Tensor,
    /// None: backward recomputes it.
    activated: Option<Tensor>,
}

/// What one layer hands to backward: the recompute policy shows only here.
#[derive(Clone, Stash)]
enum LayerStash {
    Saved(LayerSaved),
    InputOnly(Tensor),
}

impl TrainLayerBlock {
    fn new(layer: usize, model: &ModelCfg, tensor_parallel_size: &Dim, tensor_parallel: CommunicationGroup, sequence_length: u32) -> Self {
        let tp_size = tensor_parallel_size.get();
        assert!(model.num_qo_heads.get() % tp_size == 0, "num_qo_heads {} is not divisible by tp {tp_size}", model.num_qo_heads);
        assert!(model.num_kv_heads.get() % tp_size == 0, "num_kv_heads {} is not divisible by tp {tp_size}", model.num_kv_heads);
        assert!(model.intermediate.get() % tp_size == 0, "intermediate {} is not divisible by tp {tp_size}", model.intermediate);
        // Column-parallel qkv_proj, up_gate_proj: a rank gets 1/tp of heads and intermediate, the input of row-parallel o_proj, down_proj.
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
        // rope, byte placeholder: per row reads query, key ((query_width + kv_width)·2), writes packed [query | key]; cos/sin not priced.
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
        // SwiGLU, byte placeholder: per row reads 2·intermediate·2, writes intermediate·2 (op::swiglu).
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

    /// Recompute policy: what forward hands to backward.
    fn stash(saved: LayerSaved, layer_input: Tensor, policy: RecomputePolicy) -> LayerStash {
        match policy {
            RecomputePolicy::None => LayerStash::Saved(saved),
            RecomputePolicy::MlpActivation => LayerStash::Saved(LayerSaved { activated: None, ..saved }),
            RecomputePolicy::FullLayer => LayerStash::InputOnly(layer_input),
        }
    }

    /// Returns the gradient of the layer input.
    fn backward(&self, stash: &LayerStash, output_grad: Tensor) -> Tensor {
        let saved = match stash {
            LayerStash::Saved(saved) => saved.clone(),
            // Rerun the whole layer's forward (with both all-reduces and both residual adds).
            LayerStash::InputOnly(layer_input) => self.forward(*layer_input).1,
        };

        // MLP. The backward of the residual add and of g (mlp_all_reduce) is the identity and launches no kernel.
        let activated = match saved.activated {
            Some(activated) => activated,
            None => op::swiglu("activation", saved.gate_up, self.intermediate.clone()), // recompute
        };
        let activated_grad = self.down_proj.backward(activated, output_grad);
        // SwiGLU backward, byte placeholder: per row reads the gradient of activated (intermediate·2) and the forward gate_up
        // (2·intermediate·2), writes the gradient of gate_up (2·intermediate·2).
        let gate_up_grad = op::elementwise("activation.backward", &[activated_grad, saved.gate_up], vec![2 * self.intermediate.clone()], DType::Bf16);
        let mlp_input_grad = self.up_gate_proj.backward(saved.mlp_input, gate_up_grad);
        let normed_grad = op::all_reduce("mlp_tp_enter.backward", mlp_input_grad, self.tensor_parallel); // backward of f
        let post_norm_input_grad = self.post_norm.backward(&saved.post_norm, normed_grad);
        let after_attention_grad = add("residual_grad_add.mlp", output_grad, post_norm_input_grad);

        // attention
        let attention_grad = self.o_proj.backward(saved.attention_output, after_attention_grad);
        let qkv_grad = op::flash_attention_train_backward("core_attention.backward", attention_grad,
            saved.rotated_query, saved.rotated_key, saved.value, saved.attention_output, saved.logsumexp, &self.heads, self.sequence_length);
        // rope backward, byte placeholder: in place on the query and key parts (per row reads (query_width + kv_width)·2, writes the same).
        let qkv_grad = op::rope_backward("rope.backward", qkv_grad, &["query", "key"]);
        let attention_input_grad = self.qkv_proj.backward(saved.attention_input, qkv_grad);
        let normed_grad = op::all_reduce("attention_tp_enter.backward", attention_input_grad, self.tensor_parallel); // backward of f
        let input_norm_input_grad = self.input_norm.backward(&saved.input_norm, normed_grad);
        add("residual_grad_add.attention", after_attention_grad, input_norm_input_grad)
    }
}

// ───────────────────────── Model ─────────────────────────

#[derive(Clone, Stash)]
struct HeadSaved {
    final_norm: NormSaved,
    lm_head_input: Tensor,
    softmax: Tensor,
    labels: Tensor,
}

/// Everything forward hands to backward (output port "stash").
#[derive(Clone, Stash)]
pub struct ModelStash {
    token_ids: Tensor,
    /// Element i is layer i's.
    layers: Vec<LayerStash>,
    head: HeadSaved,
}

impl ModelStash {
    /// Tensors that layer `layer` hands to backward.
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
        assert!(model.vocab.get() % u32::from(tp_size) == 0, "vocab {} is not divisible by tp {tp_size}", model.vocab);
        // Vocab parallel: each rank holds vocab/tp rows of embedding and lm_head.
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

    /// All parameters: embedding, layers, final_norm, lm_head.
    fn parameters(&self) -> Vec<Tensor> {
        let mut parameters = vec![self.embedding];
        parameters.extend(self.layers.iter().flat_map(TrainLayerBlock::parameters));
        parameters.extend([self.final_norm.weight, self.lm_head.weight]);
        parameters
    }

    #[program("forward")]
    fn forward(&self) -> ModelStash {
        // The Sim DType has no 32-bit integer: token ids and labels use Fp32 to stand for 4 bytes each.
        let token_ids = dsl::input_port("token_ids", vec![Extent::BatchRows(RowCountSource::Tokens)], DType::Fp32, false);
        // embedding, byte placeholder: per token reads one table row hidden·2, writes hidden·2 (op::embedding).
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

    /// Backward of one micro-batch: gradients accumulate into the fp32 gradient buffers.
    #[program("backward")]
    fn backward(&self, stash: &ModelStash) {
        let head = &stash.head;
        let loss_grad = dsl::input_port("loss_grad", vec![Extent::BatchRows(RowCountSource::Tokens)], DType::Fp32, true);
        let logits_grad = op::cross_entropy_backward("cross_entropy.backward", loss_grad, head.softmax, head.labels);
        let lm_head_input_grad = self.lm_head.backward(head.lm_head_input, logits_grad);
        let normed_grad = op::all_reduce("lm_head_tp_enter.backward", lm_head_input_grad, self.tensor_parallel); // backward of f
        let mut grad = self.final_norm.backward(&head.final_norm, normed_grad);

        for (index, (layer, layer_stash)) in self.layers.iter().zip(&stash.layers).enumerate().rev() {
            grad = dsl::in_layer(index, || layer.backward(layer_stash, grad));
        }

        // embedding_all_reduce is g, whose backward is the identity. embedding backward, byte placeholder: per token reads the gradient
        // hidden·2 and the gradient buffer hidden·4, writes the buffer hidden·4 (op::embedding_backward).
        op::embedding_backward("embedding.backward", grad, stash.token_ids, dsl::parameter_gradient_buffer(self.embedding));
    }
}

// ───────────────────────── optimizer ─────────────────────────

/// Adam (at DP1 Megatron's distributed optimizer is not sharded, so it is plain Adam). Three fp32 states (master, exp_avg, exp_avg_sq),
/// each with as many elements as this rank has parameters.
struct AdamOptimizerBlock {
    parameters: Vec<Tensor>,
    /// master, exp_avg, exp_avg_sq.
    optimizer_states: Vec<Tensor>,
    tensor_parallel: CommunicationGroup,
}

impl AdamOptimizerBlock {
    fn new(model: &Llama3DenseTpTrain) -> Self {
        let parameters = model.parameters();
        let elements: u64 = parameters.iter().map(|parameter| parameter.element_count()).sum();
        let elements = u32::try_from(elements).unwrap_or_else(|_| panic!("{elements} parameters per rank exceed the range of Dim (u32)"));
        let optimizer_states = ["master", "exp_avg", "exp_avg_sq"].iter()
            .map(|name| dsl::optimizer_state(&format!("optimizer.{name}"), Dim::lit(elements)))
            .collect();
        AdamOptimizerBlock { parameters, optimizer_states, tensor_parallel: model.tensor_parallel }
    }

    /// Once per step, after backward of all micro-batches.
    #[program("optimizer")]
    fn step(&self) {
        let local_norm = op::multi_tensor_l2norm("grad_norm", &self.parameters);
        // Global norm: with DP1 and PP1 it spans exactly the TP group.
        let norm = op::all_reduce_fixed_shape("grad_norm_all_reduce", local_norm, self.tensor_parallel);
        op::multi_tensor_adam("adam", &self.parameters, &self.optimizer_states, norm);
    }
}

// ───────────────────────── Connecting to the simulator ─────────────────────────

/// Compiled training model: three programs and the recording (which `unison::report` checks and uses for the memory account).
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
        stash: recorded_stash.expect("forward returned the stash"),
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
    /// One micro-batch of this model.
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

    /// How often each slot counts in one execution: the product of all enclosing Scales.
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

    /// Per L1 kind: (slots, executions after applying Scale).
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

    // Expected counts (Llama-3-8B, 32 layers, all folded into one Scale{32}: each call in a layer creates one slot and executes 32 times).
    //
    // forward, outside layers: embedding (elementwise), embedding_all_reduce, final_norm (rms_norm), lm_head (single_gemm), cross_entropy
    //   (elementwise); f is an identity call and not in the cost tree.
    // forward, per layer: rms_norm ×2 (input_norm, post_norm); single_gemm ×4 (qkv, o, up_gate, down); elementwise ×4 (rope, two residual
    //   adds, SwiGLU); flash_attention_train_forward ×1; all_reduce ×2. 13 in total.
    const FORWARD: [(&str, u32, u32); 5] = [
        ("all_reduce", 2 + 1, 2 * 32 + 1),
        ("elementwise", 4 + 2, 4 * 32 + 2),
        ("flash_attention_train_forward", 1, 32),
        ("rms_norm", 2 + 1, 2 * 32 + 1),
        ("single_gemm", 4 + 1, 4 * 32 + 1),
    ];

    // backward (None), outside layers: cross_entropy.backward (elementwise), lm_head dgrad / wgrad, lm_head_tp_enter.backward
    //   (all_reduce), final_norm.backward; after the layers embedding.backward (elementwise).
    // backward, per layer: gemm_dgrad ×4, gemm_wgrad ×4 (four linears); elementwise ×4 (SwiGLU backward, rope backward, two gradient sums);
    //   all_reduce ×2 (backward of the two f); rms_norm_backward ×2; flash_attention_train_backward ×1. 17 in total.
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
            // One more SwiGLU for the recompute: one more elementwise per layer.
            RecomputePolicy::MlpActivation => entries[1] = ("elementwise", 5 + 2, 5 * 32 + 2),
            // Each layer first reruns its forward, adding the 13 forward calls per layer (all_reduce +2, elementwise +4, rms_norm 2,
            // single_gemm 4, flash_attention_train_forward 1).
            RecomputePolicy::FullLayer => {
                entries[0] = ("all_reduce", 4 + 1, 4 * 32 + 1);
                entries[1] = ("elementwise", 8 + 2, 8 * 32 + 2);
                entries.extend([("flash_attention_train_forward", 1, 32), ("rms_norm", 2, 2 * 32), ("single_gemm", 4, 4 * 32)]);
            }
        }
        expected(&entries)
    }

    // optimizer: grad_norm (multi_tensor_l2norm), grad_norm_all_reduce (TP2, all_reduce), adam (multi_tensor_adam).
    const OPTIMIZER: [(&str, u32, u32); 3] = [("all_reduce", 1, 1), ("multi_tensor_adam", 1, 1), ("multi_tensor_l2norm", 1, 1)];

    #[test]
    fn slot_counts_per_kind() {
        let bridge = PerfApiBridge::structure_only();
        for policy in POLICIES {
            let model = build_with(policy, &bridge);
            assert_eq!(kind_counts(model.forward_program().tree()), expected(&FORWARD), "{policy:?} forward");
            assert_eq!(kind_counts(model.backward_program().tree()), backward_expected(policy), "{policy:?} backward");
            assert_eq!(kind_counts(model.optimizer_program().tree()), expected(&OPTIMIZER), "{policy:?} optimizer");
            // forward: 5 outside layers + 13 per layer; backward: 6 outside layers + 17 / 18 / 30 per layer; optimizer: 3.
            let backward_layer_slots = match policy { RecomputePolicy::None => 17, RecomputePolicy::MlpActivation => 18, RecomputePolicy::FullLayer => 30 };
            assert_eq!(model.forward_program().n_slots(), 5 + 13, "{policy:?} forward slots");
            assert_eq!(model.backward_program().n_slots(), 6 + backward_layer_slots, "{policy:?} backward slots");
            assert_eq!(model.optimizer_program().n_slots(), 3, "{policy:?} optimizer slots");
        }
    }

    #[test]
    fn consistency_checks_pass() {
        let bridge = PerfApiBridge::structure_only();
        for policy in POLICIES {
            let model = build_with(policy, &bridge);
            let result = report::check(model.recording());
            assert!(result.errors.is_empty(), "{policy:?} errors: {:#?}", result.errors);
            assert!(result.warnings.is_empty(), "{policy:?} warnings: {:#?}", result.warnings);
        }
    }

    // Parameters per rank (TP2):
    //   embedding and lm_head (128256/2)·4096 = 64128·4096 = 262,668,288 each; final_norm 4096.
    //   Per layer: qkv_proj (16 + 2·4)·128·4096 = 3072·4096 = 12,582,912; o_proj 4096·2048 = 8,388,608;
    //              up_gate_proj 2·7168·4096 = 58,720,256; down_proj 4096·7168 = 29,360,128; two norms 2·4096 = 8,192.
    //              Sum 109,060,096.
    //   Total: 32·109,060,096 + 2·262,668,288 + 4,096 = 3,489,923,072 + 525,336,576 + 4,096 = 4,015,263,744.
    const PARAMETERS_PER_RANK: u64 = 4_015_263_744;

    #[test]
    fn resident_memory_matches_hand_count() {
        let bridge = PerfApiBridge::structure_only();
        let model = build_with(RecomputePolicy::None, &bridge);
        let recording = model.recording();
        let programs: Vec<usize> = ["forward", "backward", "optimizer"].iter().map(|name| recording.program_index(name)).collect();
        assert_eq!(report::parameter_count(recording, &[recording.program_index("forward")]), PARAMETERS_PER_RANK);
        let [parameters, gradients, optimizer_states] = report::resident_bytes(recording, &programs);
        assert_eq!(parameters, PARAMETERS_PER_RANK * 2, "bf16 parameters");
        assert_eq!(gradients, PARAMETERS_PER_RANK * 4, "fp32 gradient buffers");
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
            println!("{policy:?}: stash per layer {:.2} MiB, whole stash {:.0} MiB, forward peak {:.0} MiB, backward peak {:.0} MiB (at {}; {})",
                report::mib(*layer_stash_bytes.last().unwrap()), report::mib(*stash_bytes.last().unwrap()),
                report::mib(*forward_peaks.last().unwrap()), report::mib(backward.peak), report::describe_call(recording, backward.peak_call),
                backward.accuracy);
        }
        // The less is saved, the smaller the stash and the forward peak: None > MlpActivation > FullLayer.
        assert!(stash_bytes[0] > stash_bytes[1] && stash_bytes[1] > stash_bytes[2], "stash {stash_bytes:?}");
        assert!(forward_peaks[0] > forward_peaks[1] && forward_peaks[1] > forward_peaks[2], "forward peaks {forward_peaks:?}");
        // MlpActivation saves one tensor less per layer, the SwiGLU output [tokens, 7168] bf16.
        assert_eq!(layer_stash_bytes[0] - layer_stash_bytes[1], tokens * 7168 * 2);
        // FullLayer saves only the layer input [tokens, 4096] bf16.
        assert_eq!(layer_stash_bytes[2], tokens * 4096 * 2);
        // None, per layer: layer_input, normed, after_attention, mlp_input, [tokens, 4096]·2 each (normed shares storage with
        // attention_input; mlp_input aliases post_norm's output, not post_norm.input = after_attention); two rstd [tokens]·4; qkv [tokens,
        // 3072]·2; rotated [tokens, 2048 + 512]·2; attention_output [tokens, 2048]·2; logsumexp [tokens, 16]·4; gate_up [tokens, 14336]·2;
        // activated [tokens, 7168]·2.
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
                assert_eq!(memory.accuracy, report::MemoryAccuracy::Reliable, "{policy:?} {program}: {}", memory.accuracy);
            }
        }
    }

    /// Prints the rows this model needs that profile.db lacks (the to-do list on the Python side); three programs × three policies cover
    /// every kernel used. Compiling a whole program would fail at the first (kind, backend) not registered in Python, so each distinct op
    /// (by fold key) builds separately: registered ones go into the dry-run report (missing rows), unregistered ones are listed apart.
    #[test]
    #[ignore = "needs Python perf_api (reads profile.db): PYTHONPATH=<worktree> cargo test --lib unison -- --ignored"]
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
        println!("Llama-3-8B TP2 training (sequence length {SEQUENCE_LENGTH}), {} distinct ops:", seen_fold_keys.len());
        println!("registered in Python, rows missing in profile.db ({}):", report.len());
        for row in &report {
            println!("{row}");
        }
        println!("no profiler spec registered in Python ({}):", unregistered.len());
        for line in &unregistered {
            println!("{line}");
        }
    }
}
