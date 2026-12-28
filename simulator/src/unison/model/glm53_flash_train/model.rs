//! GLM-5.3-Flash training on 64 B200 (nodes of 8 GPUs on NVL8, Infiniband between nodes), as one rank sees it.
//!
//! Deployment (all build arguments, [`Glm53FlashTrainDeployment`]):
//! - attention uses CP (zigzag, two segments per rank), with the CP group inside a node;
//! - non-expert parameters are FSDP-sharded in the (dense_fsdp × cp) group and replicated across nodes (HSDP): the optimizer program
//!   all-reduces their gradients over the replicas once, without overlap; train_step does so per layer on the reduce-scatter stream;
//! - experts form an (expert_fsdp, ep) grid: each EP rank has 288 / ep local experts, sharded again in the expert_fsdp group;
//! - bf16 parameters, activations and all-gather; fp32 main_grad; fp32 Adam (master, exp_avg, exp_avg_sq);
//! - full-layer recompute: the stash holds only each layer's input (the 4 mHC streams [Tokens, 4, hidden] bf16).
//!
//! FSDP2 communication runs on CUDA streams (`dsl::start_async` / `dsl::wait`), one for all-gather and one for reduce-scatter:
//! - forward layer i waits for its own all-gather, starts that of layer i+1 (the last layer starts final norm / lm_head), then computes.
//!   The prologue starts the all-gathers of layer 0 and the embedding. Full weights are freed at the end of the module (FSDP2
//!   reshard_after_forward), marked by the identity call `reshard` (see `op::reshard_parameters`): without it the memory account by time
//!   would free each weight after its last read, which is more optimistic than FSDP2.
//! - backward layer i waits for its all-gather and starts that of layer i−1; when done it starts its own reduce-scatter without waiting, so
//!   the full gradients live until the reduce-scatter ends. The program waits for the last one at its end (FSDP2 post-backward callback).
//! - train_step runs forward + backward for micro_batch_count micro-batches, then the optimizer. Only the last micro-batch all-reduces over
//!   the replicas, and each optimizer chunk waits for its own layer's gradient sync (see `Glm53FlashTrain::train_step`).
//! Use `CompiledProgram::schedule` for time and `report::scheduled_memory` for memory.
//!
//! Groups across nodes (the experts' eFSDP group, the EP16 all-to-all, the dense all-reduce over replicas, and the dense group once
//! dense_fsdp > 1) are priced by the measured `p2p_inter` curve (`op::*_across_nodes`: a ring, or a two-segment all-to-all in DeepEP
//! internode style); groups within a node (CP, EP8, dense FSDP) use L1 `all_gather` / `reduce_scatter` / `moe_alltoall`. The group's fabric
//! decides (see `ShardingPlan::all_gather`). Not modeled: MTP, PP, TP, mega kernels.
//!
//! Approximations (each one is a modeling decision; those of the sublayers are in the module docs of kda.rs / dsa.rs / ffn.rs):
//! - the small mHC parameters (the hc mixing matrices, ...) and the RMSNorm weights except final norm are not parameters; the mHC post and
//!   the mHC backwards are elementwise byte placeholders;
//! - the schedule does not model contention between communication and compute (SMs, memory bandwidth): calls on the communication streams
//!   take their separately measured time;
//! - the all-reduce over replicas shares the reduce-scatter stream (FSDP2 has a separate all-reduce stream that waits for the
//!   reduce-scatter stream), so the next layer's reduce-scatter queues behind it, which is conservative;
//! - `report::program_memory` (recording order) is only approximate for programs with async calls; `report::scheduled_memory` is reliable;
//! - cross entropy is chunked (as in Liger's fused linear cross entropy): forward computes logits and loss per chunk and keeps only the
//!   logsumexp, backward recomputes the logits. The chunk size is a deployment parameter with Liger's formula as default. Not priced:
//!   copying each dgrad output into the full input gradient, and zeroing the full fp32 gradients (wgrad outputs, embedding table);
//! - the gradient norm all-reduce over all 64 ranks is L1 `all_reduce`: one small scalar packet, latency-bound whatever its element count.

use std::cell::RefCell;

use crate::unison::model::glm53_flash_config::Glm53FlashModelCfg;
use crate::common::Fabric;
use crate::timing::bridge::DType;
use crate::timing::kernels::{
    AllGatherSpec, AllReduceSpec, BatchedGemmSpec, P2pInterSpec, DsaMqaLogitsPrefillSpec, DsaSparseMlaAttentionSpec, DsaSparseMlaTrainBackwardSpec, DsaTopkPrefillSpec,
    ElementwiseSpec, GdnCausalConvPrefillSpec, GemmDgradSpec, GemmFp32OutputSpec, GemmWgradSpec, GroupedGemmSpec, GroupedGemmWgradSpec,
    KdaChunkPrefillSpec, KdaChunkTrainBackwardSpec, MhcPreRmsNormSpec, MoeAlltoallSpec, MultiTensorAdamSpec, MultiTensorL2normSpec, QKvRmsNormSpec,
    ReduceScatterSpec, RmsNormBackwardSpec, RmsNormSpec, SingleGemmSpec,
};
use crate::timing::{BackendDefaults, BuildError, Dim, PerfApiBridge};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::compile::{CompiledProgram, LayerFolding};
use crate::unison::dsl::{self, program, AsyncHandle, AsyncStream, CallKind, Extent, Recording, Stash, Tensor};
use crate::unison::op::moe_train::ExpertParallelTraining;
use crate::unison::op::{self, CommunicationGroup, GemmOutput};

use super::dsa::{DsaSaved, DsaTrainBlock, DsaWeights};
use super::ffn::{MlpSaved, MlpTrainBlock, MlpWeights, MoeSaved, MoeTrainBlock, MoeWeights};
use super::kda::{KdaSaved, KdaTrainBlock, KdaWeights};
use super::sharding::{gather_list, shard_ids, ShardedParameter, ShardingPlan};

/// Default candidate backends of this deployment.
/// - Inference kernels with a Python runner use the inference deployment's names (kda_chunk_prefill, some dsa kernels, mHC, q/kv norm).
/// - `moe_alltoall` uses `flashinfer_nvlink_two_sided` (vLLM `--all2all-backend=flashinfer_nvlink_two_sided`, the transport described in
///   `timing/kernels/moe_alltoall.rs`: `MnnvlMoe.mnnvl_moe_alltoallv` / `_combine`): the measured B200 rows (ep 8, slot 288, ...) are
///   under this backend. The cross-node segment of EP16 uses `p2p_inter` (two segments in DeepEP internode style, see
///   `op::moe_alltoall_across_nodes`); its intra-node segment also looks up this backend.
fn backend_defaults() -> BackendDefaults {
    // Training kernels use the implementations registered and measured in profiling (rows of 2026-11-25, NVIDIA B200):
    // - gemm forward / dgrad / wgrad: cuBLAS (TorchTitan's nn.Linear calls cuBLAS; so does the bf16 GEMM of Megatron + TE).
    // - KDA backward: the KDA training kernel of the cuDNN frontend (cudnn_frost). DSA indexer forward and sparse MLA backward: cuDNN DSA
    //   (the cuDNN DSA backend of Megatron-LM; the indexer is bf16 in training).
    // - Adam / gradient norm: torch fused Adam and foreach norm (the defaults of FSDP2 / TorchTitan).
    BackendDefaults::new()
        .kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["torch"])
        .kind_with_dtype::<GemmDgradSpec>(DType::Bf16, &["torch_cublas"])
        .kind_with_dtype::<GemmWgradSpec>(DType::Bf16, &["torch_cublas"])
        .kind::<GemmFp32OutputSpec>(&["torch_cublas"])
        .kind::<RmsNormSpec>(&["flashinfer"])
        .kind::<RmsNormBackwardSpec>(&["torch"])
        .kind::<ElementwiseSpec>(&["triton"])
        .kind::<MhcPreRmsNormSpec>(&["vllm_tilelang"])
        .kind::<GdnCausalConvPrefillSpec>(&["vllm_triton"])
        .kind::<KdaChunkPrefillSpec>(&["vllm_triton"])
        .kind::<KdaChunkTrainBackwardSpec>(&["cudnn_frost"])
        .kind::<QKvRmsNormSpec>(&["vllm_triton"])
        // GLM-5.3 MLA has no rope: q absorb / v up use the no-rope runners of inference (k=256→n=512, k=512→n=256).
        // Their dgrad is the same kind with n and k swapped, exactly the forward shape of the other one.
        .call("dsa.q_absorb", &["torch_mla_q_absorb_no_rope"])
        .call("dsa.v_up", &["torch_mla_v_up_unpadded"])
        .call("dsa.q_absorb.dgrad", &["torch_mla_v_up_unpadded"])
        .call("dsa.v_up.dgrad", &["torch_mla_q_absorb_no_rope"])
        .kind::<BatchedGemmSpec>(&["torch"])
        .kind::<DsaMqaLogitsPrefillSpec>(&["cudnn_dsa"])
        .kind::<DsaTopkPrefillSpec>(&["vllm_cuda"])
        .kind::<DsaSparseMlaAttentionSpec>(&["vllm_flashmla_bf16"])
        .kind::<DsaSparseMlaTrainBackwardSpec>(&["cudnn_dsa"])
        .kind::<GroupedGemmSpec>(&["torch"])
        .kind::<GroupedGemmWgradSpec>(&["torch"])
        // vLLM --all2all-backend=flashinfer_nvlink_two_sided (flashinfer_mnnvl has no slot_count 288 rows on B200).
        .kind::<MoeAlltoallSpec>(&["flashinfer_nvlink_two_sided"])
        .kind::<AllGatherSpec>(&["nccl"])
        .kind::<ReduceScatterSpec>(&["nccl"])
        .kind::<AllReduceSpec>(&["nccl"])
        // Groups across nodes: the nccl curve of p2p_inter (H200 rows only, see Glm53FlashTrainDeployment::cross_node_profile_gpu).
        .kind::<P2pInterSpec>(&["nccl"])
        .kind::<MultiTensorL2normSpec>(&["torch_foreach"])
        .kind::<MultiTensorAdamSpec>(&["torch_fused"])
}

/// The two FSDP2 communication streams: parameter all-gather, and gradient reduce-scatter (with the HSDP all-reduce over replicas).
const ALL_GATHER_STREAM: AsyncStream = AsyncStream::new("fsdp_all_gather");
const REDUCE_SCATTER_STREAM: AsyncStream = AsyncStream::new("fsdp_reduce_scatter");

// ───────────────────────── Deployment ─────────────────────────

/// Training deployment. Rank order: cp is innermost in the dense grid (dense_replicate, dense_fsdp, cp), ep in the expert grid
/// (expert_fsdp, ep). A group uses NVLink when its rank span (size × stride) fits in a node, Infiniband otherwise.
#[derive(Clone, Debug)]
pub struct Glm53FlashTrainDeployment {
    pub gpu_name: String,
    pub gpus_per_node: u32,
    pub dense_replicate_size: u32,
    pub dense_fsdp_size: u32,
    pub context_parallel_size: u32,
    pub expert_fsdp_size: u32,
    pub expert_parallel_size: u32,
    /// Length of one training sequence (whole sequence, before CP). A micro-batch is one sequence.
    pub sequence_length: u32,
    /// Micro-batches per step in train_step (gradient accumulation).
    pub micro_batch_count: u32,
    /// Tokens per cross entropy chunk, per rank. None takes Liger's default (see [`liger_cross_entropy_chunk_tokens`]).
    pub cross_entropy_chunk_tokens: Option<u32>,
    /// GPU whose `p2p_inter` curve prices groups across nodes, [`op::DEFAULT_CROSS_NODE_PROFILE_GPU`] ("NVIDIA H200") by default. The NIC
    /// is the limit (400G, about 48.7 GB/s), not the GPU. profile.db has no cross-node B200 rows; once measured, use the deployment's GPU.
    pub cross_node_profile_gpu: String,
}

/// The repository's GLM-5.3-Flash model config (`model/config/glm53_flash.json`, relative to the crate directory at compile time).
pub fn repository_model_cfg() -> Result<Glm53FlashModelCfg, String> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config/glm53_flash.json");
    Glm53FlashModelCfg::from_json(&path).map_err(|error| format!("failed to read {}: {error:?}", path.display()))
}

impl Glm53FlashTrainDeployment {
    /// Default deployment: 64 B200 (8 per node), dense grid (dense_replicate, dense_fsdp, cp) = (8, 1, 8), expert grid (expert_fsdp, ep)
    /// from the arguments, one micro-batch, Liger's chunk size, cross-node curve of [`crate::unison::op::DEFAULT_CROSS_NODE_PROFILE_GPU`].
    pub fn b200_64_gpus(expert_fsdp_size: u32, expert_parallel_size: u32, sequence_length: u32) -> Self {
        Glm53FlashTrainDeployment {
            gpu_name: "NVIDIA B200".into(),
            gpus_per_node: 8,
            dense_replicate_size: 8,
            dense_fsdp_size: 1,
            context_parallel_size: 8,
            expert_fsdp_size,
            expert_parallel_size,
            sequence_length,
            micro_batch_count: 1,
            cross_entropy_chunk_tokens: None,
            cross_node_profile_gpu: crate::unison::op::DEFAULT_CROSS_NODE_PROFILE_GPU.to_string(),
        }
    }
}

/// Default chunk size of Liger-Kernel's fused linear cross entropy (`src/liger_kernel/ops/fused_linear_cross_entropy.py`,
/// `fused_linear_cross_entropy_forward`: `inc_factor = cdiv(V, H)`, `chunk_size = next_power_of_2(cdiv(BT, inc_factor))`): one chunk of
/// logits [chunk, V] is about as large as the input [BT, H]. GLM-5.3-Flash (V 154880, H 4096): 512 at 16384 tokens per rank, 1024 at 32768.
pub fn liger_cross_entropy_chunk_tokens(tokens: u32, vocab: u32, hidden: u32) -> u32 {
    let increase_factor = vocab.div_ceil(hidden);
    tokens.div_ceil(increase_factor).next_power_of_two()
}

impl Glm53FlashTrainDeployment {
    /// Tokens of one micro-batch per rank: sequence length / cp.
    pub fn tokens_per_rank(&self) -> u32 {
        self.sequence_length / self.context_parallel_size
    }

    pub fn cross_entropy_chunk_tokens(&self, model: &Glm53FlashModelCfg) -> u32 {
        self.cross_entropy_chunk_tokens.unwrap_or_else(|| liger_cross_entropy_chunk_tokens(self.tokens_per_rank(), model.vocab_size, model.hidden))
    }

    pub fn world_size(&self) -> u32 {
        self.dense_replicate_size * self.dense_fsdp_size * self.context_parallel_size
    }

    fn group(&self, rank_count: u32, stride: u32) -> CommunicationGroup {
        let fabric = if rank_count * stride <= self.gpus_per_node { Fabric::Nvlink } else { Fabric::Infiniband };
        CommunicationGroup { rank_count, fabric }
    }

    pub fn context_parallel_group(&self) -> CommunicationGroup {
        self.group(self.context_parallel_size, 1)
    }

    /// Shard group of non-expert parameters: dense_fsdp × cp.
    pub fn dense_shard_group(&self) -> CommunicationGroup {
        self.group(self.dense_fsdp_size * self.context_parallel_size, 1)
    }

    /// Replica group of non-expert parameters (across nodes).
    pub fn dense_replicate_group(&self) -> CommunicationGroup {
        self.group(self.dense_replicate_size, self.dense_fsdp_size * self.context_parallel_size)
    }

    pub fn expert_parallel_group(&self) -> CommunicationGroup {
        self.group(self.expert_parallel_size, 1)
    }

    /// Shard group of expert parameters: stride ep.
    pub fn expert_shard_group(&self) -> CommunicationGroup {
        self.group(self.expert_fsdp_size, self.expert_parallel_size)
    }

    pub fn world_group(&self) -> CommunicationGroup {
        self.group(self.world_size(), 1)
    }

    /// Conditions that can be checked before recording.
    fn validate(&self, model: &Glm53FlashModelCfg) -> Result<(), String> {
        let expert_world = self.expert_fsdp_size * self.expert_parallel_size;
        if expert_world != self.world_size() {
            return Err(format!("expert grid {} × {} = {expert_world} has a different rank count from dense grid {} × {} × {} = {}", self.expert_fsdp_size,
                self.expert_parallel_size, self.dense_replicate_size, self.dense_fsdp_size, self.context_parallel_size, self.world_size()));
        }
        if model.n_routed_experts % self.expert_parallel_size != 0 {
            return Err(format!("{} experts are not divisible by EP {}", model.n_routed_experts, self.expert_parallel_size));
        }
        let zigzag_chunks = self.context_parallel_size * super::kda::SEGMENTS_PER_RANK;
        if self.sequence_length % zigzag_chunks != 0 {
            return Err(format!("sequence length {} is not divisible by the {zigzag_chunks} CP zigzag segments", self.sequence_length));
        }
        if self.sequence_length % model.index_kpool != 0 {
            return Err(format!("sequence length {} is not divisible by the indexer pool size {}", self.sequence_length, model.index_kpool));
        }
        if self.micro_batch_count == 0 {
            return Err("a step needs at least one micro-batch".to_string());
        }
        let chunk_tokens = self.cross_entropy_chunk_tokens(model);
        if chunk_tokens == 0 || self.tokens_per_rank() % chunk_tokens != 0 {
            return Err(format!("the {} tokens per rank are not divisible by the cross entropy chunk size {chunk_tokens}", self.tokens_per_rank()));
        }
        Ok(())
    }
}

/// One micro-batch: one sequence of sequence_length, split by CP into sequence_length / cp tokens per rank.
pub fn context_parallel_micro_batch(sequence_length: u32, context_parallel_size: u32) -> IterationBatch {
    let token_count = sequence_length / context_parallel_size;
    IterationBatch {
        token_count,
        padded_token_count: token_count,
        request_count: 1,
        ..Default::default()
    }
}

// ───────────────────────── Layer ─────────────────────────

enum AttentionTrain {
    Kda(KdaTrainBlock),
    Dsa(DsaTrainBlock),
}

enum FfnTrain {
    Dense(MlpTrainBlock),
    Moe(MoeTrainBlock),
}

enum AttentionWeights {
    Kda(KdaWeights),
    Dsa(DsaWeights),
}

enum FfnWeights {
    Dense(MlpWeights),
    Moe(MoeWeights),
}

/// Full weights of one layer after the all-gather.
struct LayerWeights {
    attention: AttentionWeights,
    ffn: FfnWeights,
}

impl LayerWeights {
    fn all(&self) -> Vec<Tensor> {
        let mut all = match &self.attention {
            AttentionWeights::Kda(weights) => weights.all(),
            AttentionWeights::Dsa(weights) => weights.all(),
        };
        all.extend(match &self.ffn {
            FfnWeights::Dense(weights) => weights.all(),
            FfnWeights::Moe(weights) => weights.all(),
        });
        all
    }
}

enum AttentionSaved {
    Kda(KdaSaved),
    Dsa(DsaSaved),
}

enum FfnSaved {
    Dense(MlpSaved),
    Moe(MoeSaved),
}

/// Tensors that backward reads after the in-layer recompute.
struct LayerSaved {
    attention: AttentionSaved,
    after_attention: Tensor,
    ffn: FfnSaved,
}

/// Full fp32 gradients of one layer: dense group (in the order of [`TrainLayer::trained_dense_shards`]) and expert group.
struct LayerGradients {
    dense: Vec<Tensor>,
    experts: Vec<Tensor>,
}

pub(super) struct TrainLayer {
    attention: AttentionTrain,
    ffn: FfnTrain,
    hidden: Dim,
    hc_mult: Dim,
}

impl TrainLayer {
    /// Shards of the dense all-gather (indexer included), in the order in which [`gather`](Self::gather) rebuilds the weights.
    pub(super) fn dense_shards(&self) -> Vec<&ShardedParameter> {
        let mut shards = match &self.attention {
            AttentionTrain::Kda(attention) => attention.shards(),
            AttentionTrain::Dsa(attention) => attention.shards(),
        };
        shards.extend(self.ffn_dense_shards());
        shards
    }

    fn ffn_dense_shards(&self) -> Vec<&ShardedParameter> {
        match &self.ffn {
            FfnTrain::Dense(mlp) => mlp.shards(),
            FfnTrain::Moe(moe) => moe.dense_shards(),
        }
    }

    /// Dense shards with a gradient: dense_shards without the indexer's.
    pub(super) fn trained_dense_shards(&self) -> Vec<&ShardedParameter> {
        let mut shards = match &self.attention {
            AttentionTrain::Kda(attention) => attention.shards(),
            AttentionTrain::Dsa(attention) => attention.trained_shards(),
        };
        shards.extend(self.ffn_dense_shards());
        shards
    }

    pub(super) fn expert_shards(&self) -> Vec<&ShardedParameter> {
        match &self.ffn {
            FfnTrain::Dense(_) => Vec::new(),
            FfnTrain::Moe(moe) => moe.expert_shards(),
        }
    }

    /// All shards with a gradient (the optimizer's parameters).
    pub(super) fn trained_shards(&self) -> Vec<&ShardedParameter> {
        let mut shards = self.trained_dense_shards();
        shards.extend(self.expert_shards());
        shards
    }

    /// FSDP all-gather of this layer: the dense group (`{name}.dense_all_gather`) and, for MoE, the experts (`{name}.expert_all_gather`).
    fn gather(&self, name: &str, plan: &ShardingPlan) -> LayerWeights {
        let dense = plan.all_gather(&format!("{name}.dense_all_gather"), &gather_list(&self.dense_shards()), plan.dense_group);
        let expert_shards = self.expert_shards();
        let experts = if expert_shards.is_empty() {
            Vec::new()
        } else {
            plan.all_gather(&format!("{name}.expert_all_gather"), &gather_list(&expert_shards), plan.expert_group)
        };
        let (mut dense, mut experts) = (dense.into_iter(), experts.into_iter());
        let attention = match &self.attention {
            AttentionTrain::Kda(attention) => AttentionWeights::Kda(attention.weights_from(&mut dense)),
            AttentionTrain::Dsa(attention) => AttentionWeights::Dsa(attention.weights_from(&mut dense)),
        };
        let ffn = match &self.ffn {
            FfnTrain::Dense(mlp) => FfnWeights::Dense(mlp.weights_from(&mut dense)),
            FfnTrain::Moe(moe) => FfnWeights::Moe(moe.weights_from(&mut dense, &mut experts)),
        };
        assert!(dense.next().is_none() && experts.next().is_none(), "all-gather returned more tensors than there are weights");
        LayerWeights { attention, ffn }
    }

    /// FSDP reduce-scatter of this layer's full fp32 gradients, accumulated into the shards' gradient buffers.
    fn reduce_scatter(&self, name: &str, gradients: &LayerGradients, plan: &ShardingPlan) {
        plan.reduce_scatter(&format!("{name}.dense_reduce_scatter"), &gradients.dense, &shard_ids(&self.trained_dense_shards()), plan.dense_group);
        if !gradients.experts.is_empty() {
            plan.reduce_scatter(&format!("{name}.expert_reduce_scatter"), &gradients.experts, &shard_ids(&self.expert_shards()), plan.expert_group);
        }
    }

    /// stream: the 4 mHC streams [Tokens, hc_mult, hidden]. Returns (streams for the next layer, tensors backward reads).
    fn forward(&self, weights: &LayerWeights, stream: Tensor) -> (Tensor, LayerSaved) {
        let attention_input = op::mhc_pre_rms_norm_without_weights("attn_mhc_pre", stream);
        let (attention_output, attention) = match (&self.attention, &weights.attention) {
            (AttentionTrain::Kda(block), AttentionWeights::Kda(weights)) => {
                let (output, saved) = block.forward(weights, attention_input);
                (output, AttentionSaved::Kda(saved))
            }
            (AttentionTrain::Dsa(block), AttentionWeights::Dsa(weights)) => {
                let (output, saved) = block.forward(weights, attention_input);
                (output, AttentionSaved::Dsa(saved))
            }
            _ => unreachable!("attention weights do not match the block"),
        };
        // mHC post, byte placeholder: per token reads output (hidden·2) and streams (hc_mult·hidden·2), writes new streams (not in place).
        let after_attention = op::elementwise("attn_mhc_post", &[attention_output, stream], vec![self.hc_mult.clone(), self.hidden.clone()], DType::Bf16);
        let ffn_input = op::mhc_pre_rms_norm_without_weights("ffn_mhc_pre", after_attention);
        let (ffn_output, ffn) = match (&self.ffn, &weights.ffn) {
            (FfnTrain::Dense(block), FfnWeights::Dense(weights)) => {
                let (output, saved) = block.forward(weights, ffn_input);
                (output, FfnSaved::Dense(saved))
            }
            (FfnTrain::Moe(block), FfnWeights::Moe(weights)) => {
                let (output, saved) = block.forward(weights, ffn_input);
                (output, FfnSaved::Moe(saved))
            }
            _ => unreachable!("FFN weights do not match the block"),
        };
        // Byte placeholder with the same reads and writes as attn_mhc_post.
        let output = op::elementwise("ffn_mhc_post", &[ffn_output, after_attention], vec![self.hc_mult.clone(), self.hidden.clone()], DType::Bf16);
        (output, LayerSaved { attention, after_attention, ffn })
    }

    /// Recomputes the whole layer, then runs backward. Returns (gradient of the layer input streams, full fp32 gradients).
    fn backward(&self, weights: &LayerWeights, layer_input: Tensor, output_grad: Tensor) -> (Tensor, LayerGradients) {
        // Rerun the forward (with the CP state / KV all-gathers and the EP all-to-all). The last mHC post is unread but still launches.
        let (_, saved) = self.forward(weights, layer_input);
        let stream_shape = vec![self.hc_mult.clone(), self.hidden.clone()];

        // FFN mHC post backward, byte placeholders: the sublayer output gradient reads the stream gradient (hc_mult·hidden·2), writes
        // hidden·2; the direct gradient reads it and the forward streams (2·hc_mult·hidden·2, for mixing coefficients), writes
        // hc_mult·hidden·2.
        let ffn_output_grad = op::elementwise("ffn_mhc_post.backward.sublayer", &[output_grad], vec![self.hidden.clone()], DType::Bf16);
        let after_attention_direct_grad = op::elementwise("ffn_mhc_post.backward.stream", &[output_grad, saved.after_attention], stream_shape.clone(), DType::Bf16);
        let (ffn_input_grad, mut dense, experts) = match (&self.ffn, &weights.ffn, &saved.ffn) {
            (FfnTrain::Dense(block), FfnWeights::Dense(weights), FfnSaved::Dense(saved)) => {
                let (input_grad, gradients) = block.backward(weights, saved, ffn_output_grad);
                (input_grad, gradients, Vec::new())
            }
            (FfnTrain::Moe(block), FfnWeights::Moe(weights), FfnSaved::Moe(saved)) => block.backward(weights, saved, ffn_output_grad),
            _ => unreachable!("FFN weights do not match the block"),
        };
        // mHC pre (mixing + RMSNorm) backward, byte placeholder: per token reads the sublayer input gradient (hidden·2), the forward
        // streams and their direct gradient (hc_mult·hidden·2 each), writes the stream gradient (hc_mult·hidden·2).
        let after_attention_grad = op::elementwise("ffn_mhc_pre.backward", &[ffn_input_grad, saved.after_attention, after_attention_direct_grad],
            stream_shape.clone(), DType::Bf16);

        // Attention mHC post / pre backward: same byte placeholders as for the FFN.
        let attention_output_grad = op::elementwise("attn_mhc_post.backward.sublayer", &[after_attention_grad], vec![self.hidden.clone()], DType::Bf16);
        let input_direct_grad = op::elementwise("attn_mhc_post.backward.stream", &[after_attention_grad, layer_input], stream_shape.clone(), DType::Bf16);
        let (attention_input_grad, attention_grads) = match (&self.attention, &weights.attention, &saved.attention) {
            (AttentionTrain::Kda(block), AttentionWeights::Kda(weights), AttentionSaved::Kda(saved)) => block.backward(weights, saved, attention_output_grad),
            (AttentionTrain::Dsa(block), AttentionWeights::Dsa(weights), AttentionSaved::Dsa(saved)) => block.backward(weights, saved, attention_output_grad),
            _ => unreachable!("attention weights do not match the block"),
        };
        let input_grad = op::elementwise("attn_mhc_pre.backward", &[attention_input_grad, layer_input, input_direct_grad], stream_shape, DType::Bf16);
        let mut gradients = attention_grads;
        gradients.append(&mut dense);
        (input_grad, LayerGradients { dense: gradients, experts })
    }
}

// ───────────────────────── Model ─────────────────────────

/// embedding, final norm, lm_head: sharded in the dense group (vocab 154880 is not split; FSDP splits by element).
pub(super) struct HeadParameters {
    pub(super) embedding: ShardedParameter,
    pub(super) final_norm: ShardedParameter,
    pub(super) lm_head: ShardedParameter,
}

#[derive(Clone, Stash)]
struct HeadSaved {
    /// Input of final norm (output of hc_contract).
    contracted: Tensor,
    rstd: Tensor,
    /// Input of lm_head (the chunked cross entropy backward recomputes logits from it).
    normed: Tensor,
    /// Per chunk, the tokens' logsumexp [chunk] fp32: backward gets the softmax from it and the recomputed logits.
    logsumexps: Vec<Tensor>,
    labels: Tensor,
}

/// Everything forward hands to backward (output port "stash").
#[derive(Clone, Stash)]
pub struct ModelStash {
    token_ids: Tensor,
    /// Element i is the input streams of layer i, [Tokens, hc_mult, hidden] bf16 (full-layer recompute).
    layer_inputs: Vec<Tensor>,
    head: HeadSaved,
}

impl ModelStash {
    pub fn layer_value_ids(&self) -> Vec<Tensor> {
        self.layer_inputs.clone()
    }
    pub fn head_value_ids(&self) -> Vec<Tensor> {
        let mut values = vec![self.token_ids];
        values.extend(self.head.tensor_ids());
        values
    }
}

/// Gradient syncs one micro-batch's backward starts on the reduce-scatter stream: the optimizer chunks wait for them.
struct BackwardHandles {
    /// Element i is layer i's gradient sync: its reduce-scatter or, in the last micro-batch, the all-reduce over replicas that follows it
    /// (the stream runs in order, so waiting for the all-reduce also waits for the reduce-scatter).
    layers: Vec<AsyncHandle>,
    /// The embedding's reduce-scatter, the last one started in a micro-batch: waiting for it also waits for those of final norm and
    /// lm_head.
    embedding: AsyncHandle,
}

pub(super) struct Glm53FlashTrain {
    pub(super) head: HeadParameters,
    pub(super) layers: Vec<TrainLayer>,
    pub(super) plan: ShardingPlan,
    hidden: Dim,
    hc_mult: Dim,
    vocab: Dim,
    /// Chunked cross entropy: tokens per chunk and chunk count (the micro-batch's token count is known when recording).
    cross_entropy_chunk_tokens: u32,
    cross_entropy_chunk_count: u32,
    replicate_group: CommunicationGroup,
}

impl Glm53FlashTrain {
    fn new(model: &Glm53FlashModelCfg, deployment: &Glm53FlashTrainDeployment, expert_parallel: &ExpertParallelTraining) -> Self {
        let plan = ShardingPlan::new(deployment.dense_shard_group(), deployment.expert_shard_group(), &deployment.cross_node_profile_gpu);
        let hidden = Dim::param("hidden", model.hidden);
        let hc_mult = Dim::param("hc_mult", model.hc_mult);
        let vocab = Dim::param("vocab", model.vocab_size);
        let context_parallel = deployment.context_parallel_group();
        let layers = (0..model.num_layers)
            .map(|layer| {
                let index = layer as usize;
                let attention = if model.is_kda(layer) {
                    AttentionTrain::Kda(KdaTrainBlock::new(index, model, &plan, context_parallel))
                } else {
                    AttentionTrain::Dsa(DsaTrainBlock::new(index, model, &plan, context_parallel, deployment.sequence_length))
                };
                let ffn = if model.is_dense(layer) {
                    FfnTrain::Dense(MlpTrainBlock::new(index, "dense_ffn", &hidden, Dim::param("intermediate", model.intermediate_size), &plan))
                } else {
                    FfnTrain::Moe(MoeTrainBlock::new(index, model, &plan, expert_parallel.clone(), deployment.gpus_per_node))
                };
                TrainLayer { attention, ffn, hidden: hidden.clone(), hc_mult: hc_mult.clone() }
            })
            .collect();
        let head = HeadParameters {
            embedding: plan.dense_parameter("embedding.weight", vec![vocab.clone(), hidden.clone()]),
            final_norm: plan.dense_parameter("final_norm.weight", vec![hidden.clone()]),
            lm_head: plan.dense_parameter("lm_head.weight", vec![vocab.clone(), hidden.clone()]),
        };
        let cross_entropy_chunk_tokens = deployment.cross_entropy_chunk_tokens(model);
        Glm53FlashTrain {
            head,
            layers,
            plan,
            hidden,
            hc_mult,
            vocab,
            cross_entropy_chunk_tokens,
            cross_entropy_chunk_count: deployment.tokens_per_rank() / cross_entropy_chunk_tokens,
            replicate_group: deployment.dense_replicate_group(),
        }
    }

    fn head_gather_list(&self) -> Vec<(Tensor, Vec<Dim>)> {
        gather_list(&[&self.head.final_norm, &self.head.lm_head])
    }

    #[program("forward")]
    fn forward(&self) -> ModelStash {
        let (stash, losses) = self.forward_pass();
        dsl::output_port("loss", losses);
        dsl::output_port("stash", stash.tensor_ids());
        stash
    }

    /// Forward of one micro-batch. FSDP2 prefetch: layer i waits for its all-gather, starts that of layer i+1 on the all-gather stream (the
    /// last layer starts final norm and lm_head), computes, and reshards at the end of the module. Returns (stash, loss of each chunk).
    fn forward_pass(&self) -> (ModelStash, Vec<Tensor>) {
        // The Sim DType has no 32-bit integer: token ids and labels use Fp32 to stand for 4 bytes each.
        let token_ids = dsl::input_port(&dsl::layer_qualified_name("token_ids"), vec![Extent::BatchRows(RowCountSource::Tokens)], DType::Fp32, false);
        let labels = dsl::input_port(&dsl::layer_qualified_name("labels"), vec![Extent::BatchRows(RowCountSource::Tokens)], DType::Fp32, false);
        // Prologue: the all-gathers of the embedding and then layer 0 start on the all-gather stream. The embedding waits only for its own,
        // so layer 0's overlaps the embedding's computation.
        let (embedding_gather, embedding_table) = dsl::start_async(ALL_GATHER_STREAM, || {
            self.plan.all_gather("embedding.all_gather", &gather_list(&[&self.head.embedding]), self.plan.dense_group)[0]
        });
        let (mut layer_gather, mut weights) = dsl::start_async(ALL_GATHER_STREAM, || self.layers[0].gather("prologue", &self.plan));
        dsl::wait(embedding_gather);
        // embedding, byte placeholder: per token reads one table row hidden·2, writes hidden·2 (op::embedding).
        let embedded = op::embedding("embedding", token_ids, embedding_table);
        op::reshard_parameters("embedding.reshard", &[embedding_table]);
        // Expand to the 4 streams, byte placeholder: per token reads hidden·2, writes hc_mult·hidden·2.
        let mut stream = op::elementwise("hc_expand", &[embedded], vec![self.hc_mult.clone(), self.hidden.clone()], DType::Bf16);

        let mut layer_inputs = Vec::new();
        let last_layer = self.layers.len() - 1;
        let mut head_gather = None;
        for (index, layer) in self.layers.iter().enumerate() {
            layer_inputs.push(stream);
            let (output, next_gather) = dsl::in_layer(index, || {
                dsl::wait(layer_gather);
                let next_gather = if index < last_layer {
                    Some(dsl::start_async(ALL_GATHER_STREAM, || self.layers[index + 1].gather("prefetch", &self.plan)))
                } else {
                    head_gather = Some(dsl::start_async(ALL_GATHER_STREAM, || {
                        self.plan.all_gather("head.dense_all_gather", &self.head_gather_list(), self.plan.dense_group)
                    }));
                    None
                };
                let (output, _) = layer.forward(&weights, stream);
                op::reshard_parameters("reshard", &weights.all());
                (output, next_gather)
            });
            stream = output;
            if let Some((next_handle, next_weights)) = next_gather {
                layer_gather = next_handle;
                weights = next_weights;
            }
        }

        let (head_handle, head_weights) = head_gather.expect("the last layer starts the head's all-gather");
        dsl::wait(head_handle);
        let (final_norm, lm_head) = (head_weights[0], head_weights[1]);
        // Merge the 4 streams into one, byte placeholder: per token reads hc_mult·hidden·2, writes hidden·2.
        let contracted = op::elementwise("hc_contract", &[stream], vec![self.hidden.clone()], DType::Bf16);
        let (normed, rstd) = op::rms_norm_with_rstd("final_norm", contracted, final_norm);
        // Chunked cross entropy (as in Liger's fused linear cross entropy): each chunk computes logits [chunk, vocab] and the loss, and
        // keeps only the logsumexp, not the fp32 softmax; backward recomputes logits per chunk. One logits chunk is alive at a time.
        let mut losses = Vec::new();
        let mut logsumexps = Vec::new();
        for chunk in 0..self.cross_entropy_chunk_count {
            let normed_chunk = dsl::view_row_chunk(normed, self.cross_entropy_chunk_tokens, &format!("final_norm.output.chunk_{chunk}"));
            let labels_chunk = dsl::view_row_chunk(labels, self.cross_entropy_chunk_tokens, &format!("labels.chunk_{chunk}"));
            let logits = op::gemm("lm_head", normed_chunk, lm_head.transposed(), GemmOutput::New);
            let (loss, logsumexp) = op::cross_entropy_chunk_forward("cross_entropy", logits, labels_chunk);
            losses.push(loss);
            logsumexps.push(logsumexp);
        }
        op::reshard_parameters("head.reshard", &[final_norm, lm_head]);
        let stash = ModelStash { token_ids, layer_inputs, head: HeadSaved { contracted, rstd, normed, logsumexps, labels } };
        (stash, losses)
    }

    /// Backward of one micro-batch: full gradients are reduce-scattered into the shards' fp32 gradient buffers. FSDP2 waits for them at the
    /// end of backward (the root's post-backward callback), so the program ends by waiting for the last one started, the embedding's.
    #[program("backward")]
    fn backward(&self, stash: &ModelStash) {
        let handles = self.backward_pass(stash, false);
        dsl::wait(handles.embedding);
    }

    /// Backward of one micro-batch. Prefetch: it starts with the all-gathers of the head and layer 44; layer i waits for its own, then
    /// starts that of layer i−1. When layer i is done it starts its reduce-scatter on the reduce-scatter stream at once, without waiting:
    /// the full gradients are freed when the reduce-scatter ends (in the memory account by time they live until their last reader ends).
    ///
    /// all_reduce_replicas: in the last micro-batch an all-reduce over replicas of the dense shard gradients follows each layer's
    /// reduce-scatter (HSDP, like a DDP bucket; earlier micro-batches only accumulate). It shares the reduce-scatter stream (FSDP2 has a
    /// separate all-reduce stream that waits for the reduce-scatter stream), so the next layer's reduce-scatter queues behind it, which is
    /// conservative. It is recorded outside the layer, so the layers of all micro-batches stay identical and fold into one set of slots.
    fn backward_pass(&self, stash: &ModelStash, all_reduce_replicas: bool) -> BackwardHandles {
        let head = &stash.head;
        let loss_grad = dsl::input_port(&dsl::layer_qualified_name("loss_grad"), vec![Extent::BatchRows(RowCountSource::Tokens)], DType::Fp32, true);
        let last_layer = self.layers.len() - 1;
        let (head_gather, head_weights) = dsl::start_async(ALL_GATHER_STREAM, || {
            self.plan.all_gather("head.dense_all_gather", &self.head_gather_list(), self.plan.dense_group)
        });
        let (mut layer_gather, mut weights) = dsl::start_async(ALL_GATHER_STREAM, || self.layers[last_layer].gather("prefetch", &self.plan));
        dsl::wait(head_gather);
        let (final_norm, lm_head) = (head_weights[0], head_weights[1]);

        // Backward of the chunked cross entropy: each chunk recomputes logits and gets their gradient from the logsumexp; dgrad fills the
        // full lm_head input gradient chunk by chunk (that copy is not priced); wgrad accumulates into the full fp32 gradient.
        let normed_grad = dsl::uninitialized_activation("lm_head.dgrad.output", vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(self.hidden.clone())],
            DType::Bf16, true);
        let mut lm_head_grad = None;
        for chunk in 0..self.cross_entropy_chunk_count {
            let chunk_tokens = self.cross_entropy_chunk_tokens;
            let normed_chunk = dsl::view_row_chunk(head.normed, chunk_tokens, &format!("final_norm.output.chunk_{chunk}"));
            let labels_chunk = dsl::view_row_chunk(head.labels, chunk_tokens, &format!("labels.chunk_{chunk}"));
            let loss_grad_chunk = dsl::view_row_chunk(loss_grad, chunk_tokens, &format!("loss_grad.chunk_{chunk}"));
            let logits = op::gemm("lm_head.recompute", normed_chunk, lm_head.transposed(), GemmOutput::New);
            let logits_grad = op::cross_entropy_chunk_backward("cross_entropy.backward", loss_grad_chunk, logits, head.logsumexps[chunk as usize], labels_chunk);
            let normed_grad_chunk = op::gemm("lm_head.dgrad", logits_grad, lm_head, GemmOutput::New);
            dsl::record_call(CallKind::Identity, "lm_head.dgrad.store_chunk", vec![normed_grad_chunk], vec![normed_grad], None);
            lm_head_grad = Some(match lm_head_grad {
                None => op::gemm_wgrad_new_gradient("lm_head.wgrad", logits_grad, normed_chunk),
                Some(gradient) => op::gemm("lm_head.wgrad", logits_grad.transposed(), normed_chunk, GemmOutput::AccumulateInto(gradient)),
            });
        }
        let lm_head_grad = lm_head_grad.expect("at least one chunk");
        let (contracted_grad, final_norm_grad) = op::rms_norm_backward_new_gradient("final_norm.backward", normed_grad, head.contracted, head.rstd, final_norm);
        op::reshard_parameters("head.reshard", &[final_norm, lm_head]);
        let (head_reduce_scatter, ()) = dsl::start_async(REDUCE_SCATTER_STREAM, || {
            self.plan.reduce_scatter("head.dense_reduce_scatter", &[final_norm_grad, lm_head_grad],
                &[self.head.final_norm.shard, self.head.lm_head.shard], self.plan.dense_group)
        });
        // hc_contract backward, byte placeholder: per token reads hidden·2, writes hc_mult·hidden·2.
        let mut stream_grad = op::elementwise("hc_contract.backward", &[contracted_grad], vec![self.hc_mult.clone(), self.hidden.clone()], DType::Bf16);

        let mut layer_handles = vec![head_reduce_scatter; self.layers.len()];
        for index in (0..self.layers.len()).rev() {
            let layer = &self.layers[index];
            let layer_input = stash.layer_inputs[index];
            let (input_grad, reduce_scatter, previous_gather) = dsl::in_layer(index, || {
                dsl::wait(layer_gather);
                let previous_gather = (index > 0).then(|| dsl::start_async(ALL_GATHER_STREAM, || self.layers[index - 1].gather("prefetch", &self.plan)));
                let (input_grad, gradients) = layer.backward(&weights, layer_input, stream_grad);
                op::reshard_parameters("reshard", &weights.all());
                let (reduce_scatter, ()) = dsl::start_async(REDUCE_SCATTER_STREAM, || layer.reduce_scatter("reduce_scatter", &gradients, &self.plan));
                (input_grad, reduce_scatter, previous_gather)
            });
            // Layer 0's all-reduce does not start here: the micro-batch's out-of-layer epilogue follows it, and recording them together
            // would make the last micro-batch's epilogue differ from the others (extra slots). train_step starts it after that.
            layer_handles[index] = if all_reduce_replicas && self.replicate_group.rank_count > 1 && index > 0 {
                self.replica_all_reduce("replica_grad_all_reduce", &layer.trained_dense_shards())
            } else {
                reduce_scatter
            };
            stream_grad = input_grad;
            if let Some((previous_handle, previous_weights)) = previous_gather {
                layer_gather = previous_handle;
                weights = previous_weights;
            }
        }

        // Epilogue: backward and reduce-scatter of the embedding.
        // hc_expand backward, byte placeholder: per token reads hc_mult·hidden·2, writes hidden·2.
        let embedded_grad = op::elementwise("hc_expand.backward", &[stream_grad], vec![self.hidden.clone()], DType::Bf16);
        let table_grad = op::embedding_backward_new_gradient("embedding.backward", embedded_grad, stash.token_ids, vec![self.vocab.clone(), self.hidden.clone()]);
        let (embedding_reduce_scatter, ()) = dsl::start_async(REDUCE_SCATTER_STREAM, || {
            self.plan.reduce_scatter("embedding.reduce_scatter", &[table_grad], &[self.head.embedding.shard], self.plan.dense_group)
        });
        BackwardHandles { layers: layer_handles, embedding: embedding_reduce_scatter }
    }

    /// One step: forward + backward for micro_batch_count micro-batches, then the optimizer.
    /// - Earlier micro-batches wait for the last reduce-scatter at the end (FSDP2 post-backward callback); gradients only accumulate.
    /// - The last micro-batch follows each layer's reduce-scatter with the all-reduce over replicas and does not wait at the end; those of
    ///   head and embedding start after backward (FSDP2 reduces the root module last). Each optimizer chunk waits for its own gradient
    ///   sync, so the grad norm of layers that are ready first (backward runs from layer 44 down) can overlap later layers' communication.
    #[program("train_step")]
    fn train_step(&self, optimizer: &AdamOptimizerBlock, micro_batch_count: u32) {
        let mut last_handles = None;
        for micro_batch in 0..micro_batch_count as usize {
            let is_last = micro_batch + 1 == micro_batch_count as usize;
            let handles = dsl::in_micro_batch(micro_batch, || {
                let (stash, losses) = self.forward_pass();
                dsl::output_port(&dsl::layer_qualified_name("loss"), losses);
                let handles = self.backward_pass(&stash, is_last);
                if !is_last {
                    dsl::wait(handles.embedding);
                }
                handles
            });
            last_handles = Some(handles);
        }
        let mut handles = last_handles.expect("at least one micro-batch");
        let head_gradients_ready = if self.replicate_group.rank_count > 1 {
            handles.layers[0] = self.replica_all_reduce("replica_grad_all_reduce", &self.layers[0].trained_dense_shards());
            self.replica_all_reduce("head.replica_grad_all_reduce", &[&self.head.embedding, &self.head.final_norm, &self.head.lm_head])
        } else {
            handles.embedding
        };
        optimizer.step_after_gradient_sync(&handles.layers, head_gradients_ready);
    }

    /// Starts the all-reduce over replicas of these dense shard gradients (HSDP replicate axis) on the reduce-scatter stream.
    fn replica_all_reduce(&self, name: &str, shards: &[&ShardedParameter]) -> AsyncHandle {
        let buffers: Vec<Tensor> = shard_ids(shards).into_iter().map(dsl::parameter_gradient_buffer).collect();
        dsl::start_async(REDUCE_SCATTER_STREAM, || all_reduce_replica_gradients(name, &buffers, self.replicate_group, &self.plan.cross_node_profile_gpu)).0
    }
}

/// All-reduce of dense shard gradients over replicas: ring over `p2p_inter` when the group spans nodes, L1 `all_reduce` within a node.
fn all_reduce_replica_gradients(name: &str, gradient_buffers: &[Tensor], replicate_group: CommunicationGroup, cross_node_profile_gpu: &str) {
    match replicate_group.fabric {
        Fabric::Infiniband => op::all_reduce_gradients_across_nodes(name, gradient_buffers, replicate_group, cross_node_profile_gpu),
        _ => op::all_reduce_gradients(name, gradient_buffers, replicate_group),
    }
}

// ───────────────────────── optimizer ─────────────────────────

/// Adam for one chunk of parameters: the shards and three fp32 states (master, exp_avg, exp_avg_sq; elements = sum over the shards).
/// One chunk per layer, plus one for embedding / final norm / lm_head: all parameters of a rank exceed u32 (Dim), and the multi-tensor
/// kernel launches by chunk anyway.
struct AdamChunk {
    parameters: Vec<Tensor>,
    optimizer_states: Vec<Tensor>,
}

impl AdamChunk {
    fn new(prefix: &str, parameters: Vec<Tensor>) -> Self {
        let elements: u64 = parameters.iter().map(|parameter| parameter.element_count()).sum();
        let elements = u32::try_from(elements).unwrap_or_else(|_| panic!("{prefix}: {elements} parameters exceed the range of Dim (u32)"));
        let optimizer_states = ["master", "exp_avg", "exp_avg_sq"].iter()
            .map(|name| dsl::optimizer_state(&format!("{prefix}optimizer.{name}"), Dim::lit(elements)))
            .collect();
        AdamChunk { parameters, optimizer_states }
    }
}

struct AdamOptimizerBlock {
    /// Element i is layer i's.
    layers: Vec<AdamChunk>,
    head: AdamChunk,
    /// Dense gradients all-reduced over replicas (trained non-expert shards). Experts have no replica: one rank per (expert_fsdp, ep).
    replicated_parameters: Vec<Tensor>,
    replicate_group: CommunicationGroup,
    world_group: CommunicationGroup,
    cross_node_profile_gpu: String,
}

impl AdamOptimizerBlock {
    fn new(model: &Glm53FlashTrain, deployment: &Glm53FlashTrainDeployment) -> Self {
        let layers = model.layers.iter().enumerate()
            .map(|(index, layer)| AdamChunk::new(&format!("layers.{index}."), shard_ids(&layer.trained_shards())))
            .collect();
        let head_parameters = shard_ids(&[&model.head.embedding, &model.head.final_norm, &model.head.lm_head]);
        let mut replicated_parameters: Vec<Tensor> = model.layers.iter().flat_map(|layer| shard_ids(&layer.trained_dense_shards())).collect();
        replicated_parameters.extend(&head_parameters);
        AdamOptimizerBlock {
            layers,
            head: AdamChunk::new("head.", head_parameters),
            replicated_parameters,
            replicate_group: deployment.dense_replicate_group(),
            world_group: deployment.world_group(),
            cross_node_profile_gpu: deployment.cross_node_profile_gpu.clone(),
        }
    }

    /// Once per step, after backward of all micro-batches (a separate program: gradient syncs already ended in the backward program).
    #[program("optimizer")]
    fn step(&self) {
        // HSDP: sum the dense shard gradients over replicas in one call, without overlap.
        let replicated_buffers: Vec<Tensor> = self.replicated_parameters.iter().map(|parameter| dsl::parameter_gradient_buffer(*parameter)).collect();
        all_reduce_replica_gradients("replica_grad_all_reduce", &replicated_buffers, self.replicate_group, &self.cross_node_profile_gpu);
        let mut squared_norms: Vec<Tensor> = self.layers.iter().enumerate()
            .map(|(index, chunk)| dsl::in_layer(index, || op::multi_tensor_l2norm("grad_norm", &chunk.parameters)))
            .collect();
        squared_norms.push(op::multi_tensor_l2norm("head.grad_norm", &self.head.parameters));
        // The chunks' squared norms form one small packet, summed over all ranks once.
        let norm = op::all_reduce_scalars("grad_norm_all_reduce", &squared_norms, self.world_group);
        for (index, chunk) in self.layers.iter().enumerate() {
            dsl::in_layer(index, || op::multi_tensor_adam("adam", &chunk.parameters, &chunk.optimizer_states, norm));
        }
        op::multi_tensor_adam("head.adam", &self.head.parameters, &self.head.optimizer_states, norm);
    }

    /// Optimizer inside train_step: each chunk's grad norm first waits for its gradient sync (layer_handles[i] is layer i's, head_handle
    /// that of embedding / final norm / lm_head). Chunks run in the order gradients become ready (layer 44 → layer 0 → head), so early ones
    /// overlap later communication. The gradient norm needs every chunk, so Adam comes after its all-reduce and overlaps no communication.
    fn step_after_gradient_sync(&self, layer_handles: &[AsyncHandle], head_handle: AsyncHandle) {
        let mut squared_norms = Vec::new();
        for (index, chunk) in self.layers.iter().enumerate().rev() {
            squared_norms.push(dsl::in_layer(index, || {
                dsl::wait(layer_handles[index]);
                op::multi_tensor_l2norm("grad_norm", &chunk.parameters)
            }));
        }
        dsl::wait(head_handle);
        squared_norms.push(op::multi_tensor_l2norm("head.grad_norm", &self.head.parameters));
        let norm = op::all_reduce_scalars("grad_norm_all_reduce", &squared_norms, self.world_group);
        for (index, chunk) in self.layers.iter().enumerate() {
            dsl::in_layer(index, || op::multi_tensor_adam("adam", &chunk.parameters, &chunk.optimizer_states, norm));
        }
        op::multi_tensor_adam("head.adam", &self.head.parameters, &self.head.optimizer_states, norm);
    }
}

// ───────────────────────── Connecting to the simulator ─────────────────────────

/// Communication bytes of one layer per micro-batch, per rank.
#[derive(Clone, Debug)]
pub struct LayerCommunication {
    /// Full bf16 weights of the dense all-gather, in bytes (once in forward, once in backward).
    pub dense_gather_bytes: u64,
    /// Full bf16 weights of the expert all-gather, in bytes (once in forward, once in backward).
    pub expert_gather_bytes: u64,
    /// Full fp32 gradients of the dense reduce-scatter, in bytes (once in backward).
    pub dense_reduce_scatter_bytes: u64,
    /// Full fp32 gradients of the expert reduce-scatter, in bytes (once in backward).
    pub expert_reduce_scatter_bytes: u64,
    pub is_moe: bool,
}

/// Compiled training model: forward, backward, optimizer, train_step (the whole step), and the recording (for `unison::report`).
pub struct UnisonGlm53FlashTrainModel {
    pub name: String,
    pub deployment: Glm53FlashTrainDeployment,
    pub expert_parallel: ExpertParallelTraining,
    pub layer_communication: Vec<LayerCommunication>,
    cross_entropy_chunk_tokens: u32,
    recording: Recording,
    stash: ModelStash,
    forward: CompiledProgram,
    backward: CompiledProgram,
    optimizer: CompiledProgram,
    train_step: CompiledProgram,
}

fn full_bytes(parameters: &[&ShardedParameter], dtype: DType) -> u64 {
    parameters.iter().map(|parameter| parameter.full_element_count() * u64::from(dtype.size_bytes())).sum()
}

/// Uniform routing: each of this rank's 288 / ep experts gets 1e6 / 288 ppm.
fn uniform_expert_parallel(model: &Glm53FlashModelCfg, deployment: &Glm53FlashTrainDeployment) -> ExpertParallelTraining {
    let local_experts = model.n_routed_experts / deployment.expert_parallel_size;
    ExpertParallelTraining {
        group: deployment.expert_parallel_group(),
        num_experts: model.n_routed_experts,
        top_k: model.num_experts_per_tok,
        local_ppm: vec![1_000_000 / model.n_routed_experts; local_experts as usize],
    }
}

pub fn build(model_name: String, model: &Glm53FlashModelCfg, deployment: &Glm53FlashTrainDeployment, folding: LayerFolding, bridge: &PerfApiBridge)
    -> Result<UnisonGlm53FlashTrainModel, BuildError> {
    deployment.validate(model).map_err(|reason| BuildError::InvalidProgram { program: model_name.clone(), reason })?;
    let expert_parallel = uniform_expert_parallel(model, deployment);
    let recorded = RefCell::new(None);
    let mut sharding_errors = Vec::new();
    let recording = dsl::record(&deployment.gpu_name, || {
        let train_model = Glm53FlashTrain::new(model, deployment, &expert_parallel);
        // With an indivisible shard, record no program (the all-gather would panic on the element count); the error is returned below.
        sharding_errors = train_model.plan.take_errors();
        if !sharding_errors.is_empty() {
            return;
        }
        let optimizer = AdamOptimizerBlock::new(&train_model, deployment);
        let stash = train_model.forward();
        train_model.backward(&stash);
        optimizer.step();
        train_model.train_step(&optimizer, deployment.micro_batch_count);
        let layer_communication = train_model.layers.iter().map(|layer| LayerCommunication {
            dense_gather_bytes: full_bytes(&layer.dense_shards(), DType::Bf16),
            expert_gather_bytes: full_bytes(&layer.expert_shards(), DType::Bf16),
            dense_reduce_scatter_bytes: full_bytes(&layer.trained_dense_shards(), DType::Fp32),
            expert_reduce_scatter_bytes: full_bytes(&layer.expert_shards(), DType::Fp32),
            is_moe: !layer.expert_shards().is_empty(),
        }).collect::<Vec<_>>();
        *recorded.borrow_mut() = Some((stash, layer_communication));
    });
    if !sharding_errors.is_empty() {
        let shown: Vec<&str> = sharding_errors.iter().take(3).map(String::as_str).collect();
        return Err(BuildError::InvalidProgram { program: model_name,
            reason: format!("uneven FSDP shards ({} parameters): {}, ...", sharding_errors.len(), shown.join("; ")) });
    }
    let (stash, layer_communication) = recorded.into_inner().expect("the recording ran to the end");
    let backend_defaults = backend_defaults();
    let forward = CompiledProgram::build(&recording, "forward", &model_name, folding, &backend_defaults, bridge)?;
    let backward = CompiledProgram::build(&recording, "backward", &model_name, folding, &backend_defaults, bridge)?;
    let optimizer = CompiledProgram::build(&recording, "optimizer", &model_name, folding, &backend_defaults, bridge)?;
    let train_step = CompiledProgram::build(&recording, "train_step", &model_name, folding, &backend_defaults, bridge)?;
    Ok(UnisonGlm53FlashTrainModel {
        name: model_name,
        deployment: deployment.clone(),
        expert_parallel,
        layer_communication,
        cross_entropy_chunk_tokens: deployment.cross_entropy_chunk_tokens(model),
        recording,
        stash,
        forward,
        backward,
        optimizer,
        train_step,
    })
}

impl UnisonGlm53FlashTrainModel {
    pub fn forward_program(&self) -> &CompiledProgram {
        &self.forward
    }
    pub fn backward_program(&self) -> &CompiledProgram {
        &self.backward
    }
    pub fn optimizer_program(&self) -> &CompiledProgram {
        &self.optimizer
    }
    /// The whole step (forward + backward of micro_batch_count micro-batches, then the optimizer): `schedule` lays it out by stream.
    pub fn train_step_program(&self) -> &CompiledProgram {
        &self.train_step
    }
    pub fn recording(&self) -> &Recording {
        &self.recording
    }
    pub fn stash(&self) -> &ModelStash {
        &self.stash
    }
    /// Tokens per cross entropy chunk, per rank.
    pub fn cross_entropy_chunk_tokens(&self) -> u32 {
        self.cross_entropy_chunk_tokens
    }
    /// One micro-batch of this deployment.
    pub fn micro_batch(&self) -> IterationBatch {
        context_parallel_micro_batch(self.deployment.sequence_length, self.deployment.context_parallel_size)
    }
}

#[cfg(test)]
pub(super) fn backend_defaults_for_tests() -> BackendDefaults {
    backend_defaults()
}
