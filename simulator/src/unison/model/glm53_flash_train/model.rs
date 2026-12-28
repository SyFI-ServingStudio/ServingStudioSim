//! GLM-5.3-Flash 训练：64 张 B200（每节点 8 张 NVL8，节点间 Infiniband），每 rank 的视角。
//!
//! 部署（全是 build 参数，[`Glm53FlashTrainDeployment`]）：
//! - attention 是 CP（zigzag，每 rank 两段），CP 组在节点内；
//! - 非专家参数在 (dense_fsdp × cp) 组内 FSDP 切分、跨节点 replicate（HSDP）：单独的 optimizer 程序里一次跨副本的梯度
//!   all-reduce，不重叠；train_step 里按层在 reduce-scatter stream 上发出；
//! - 专家是 (expert_fsdp, ep) 网格：每个 EP rank 有 288 / ep 个本地专家，本地专家再在 expert_fsdp 组内切分；
//! - bf16 参数、激活和 all-gather；fp32 main_grad；fp32 Adam（master、exp_avg、exp_avg_sq）；
//! - 整层重算：stash 每层只有层输入（4 路 mHC 流 [Tokens, 4, hidden] bf16）。
//!
//! FSDP2 的通信用 CUDA stream 写（`dsl::start_async` / `dsl::wait`，all-gather 一条 stream、reduce-scatter 一条）：
//! - forward 第 i 层开始时 wait 第 i 层的 all-gather，发出第 i+1 层的（最后一层发出 final norm / lm_head 的），再算第 i 层；
//!   第 0 层和 embedding 的 all-gather 在序言里发出。完整权重在模块结束时释放（FSDP2 reshard_after_forward，用恒等调用
//!   `reshard` 标出，见 `op::reshard_parameters`：没有它，按时间的内存账会在每块权重最后一次被读时就释放，比 FSDP2 乐观）。
//! - backward 第 i 层开始时 wait 第 i 层的 all-gather，发出第 i−1 层的；算完后发出本层的 reduce-scatter，不 wait：完整梯度
//!   活到 reduce-scatter 结束。backward 程序结束时 wait 最后一个 reduce-scatter（FSDP2 的 post-backward 回调）。
//! - train_step：micro_batch_count 个 micro-batch 依次 forward + backward，再 optimizer；只在最后一个 micro-batch 做跨副本
//!   all-reduce，optimizer 的各段各自 wait 自己那层的梯度同步（见 `Glm53FlashTrain::train_step`）。
//! 排时间用 `CompiledProgram::schedule`，内存用 `report::scheduled_memory`。
//!
//! 跨节点的组（专家的 eFSDP 组、EP16 的 all-to-all、稠密的跨副本 all-reduce；以及将来 dense_fsdp > 1 时跨节点的稠密组）
//! 用 `p2p_inter` 的实测曲线计价（`op::*_across_nodes`：ring 或 DeepEP internode 式的两段 all-to-all），节点内的组（CP、EP8、
//! dense FSDP）照旧用 L1 `all_gather` / `reduce_scatter` / `moe_alltoall`。按组的 fabric 选（见 `ShardingPlan::all_gather`）。
//! 梯度范数的标量 all-reduce 跨全部 rank，仍用 L1 `all_reduce`（一个小包，延迟为主）。
//!
//! 不做：MTP、PP、TP、mega kernel。
//!
//! 近似（注释即建模决策；各子层自己的近似写在 kda.rs / dsa.rs / ffn.rs 的模块注释里）：
//! - mHC 的小参数（hc 混合矩阵等）、各 RMSNorm 的 weight（final norm 除外）没有建成参数；mHC 的 post 和各 backward 用
//!   elementwise 字节占位；
//! - 排时间不建模通信与计算的争用（SM、显存带宽），通信 stream 上的调用按单独测出的时长走；
//! - 跨副本 all-reduce 和 reduce-scatter 排在同一条 stream 上（FSDP2 用单独的 all-reduce stream 等 reduce-scatter stream），
//!   下一层的 reduce-scatter 排在这次 all-reduce 后面，偏保守；
//! - 顺序内存时间线（`report::program_memory`）对含 async 的程序只是近似；按时间的内存账（`report::scheduled_memory`）可靠；
//! - cross entropy 分块（Liger 的 fused linear cross entropy 的做法）：forward 每块算 logits 和 loss，只存 logsumexp；
//!   backward 每块重算 logits。块大小是部署参数，默认取 Liger 的公式；dgrad 输出存进完整输入梯度的拷贝没有计价；
//! - 完整 fp32 梯度（wgrad 的输出）的清零、embedding 完整表梯度的清零没有计价；
//! - 梯度范数的 all-reduce 跨全部 64 个 rank，一个标量包，元素数不影响计价。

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

/// 部署：每个 kernel 的默认候选 backend。
/// - 有 Python runner 的推理 kernel 沿用推理部署的名字（kda_chunk_prefill、dsa 的几个、mHC、q/kv norm 等）；
/// - 训练 kernel 的 backend 是契约占位（Python runner 还没写，profile.db 没有行），名字取训练里实际调用的库：
///   gemm / dgrad / wgrad 和 RMSNorm 是 Transformer Engine，集合通信是 NCCL，optimizer 是 Apex，KDA backward 是 FLA，
///   稀疏 MLA backward 是 TileLang（DeepSeek V3.2 的训练 kernel），专家 wgrad 是 Transformer Engine 的 grouped gemm；
/// - `moe_alltoall` 用 `flashinfer_nvlink_two_sided`（vLLM `--all2all-backend=flashinfer_nvlink_two_sided`，即
///   `timing/kernels/moe_alltoall.rs` 文档描述的那条传输：`MnnvlMoe.mnnvl_moe_alltoallv` / `_combine`）：B200 的实测行
///   （ep 8、slot 288 等）都在这个 backend 名下；EP16 跨节点的部分另用 `p2p_inter`（DeepEP internode 式的两段，见
///   `op::moe_alltoall_across_nodes`），节点内段也查这个 backend。
fn backend_defaults() -> BackendDefaults {
    // 训练 kernel 的 backend 取 profiling 里实际注册、实测过的实现（2026-11-25 的 profile 行，NVIDIA B200）：
    // - gemm 前向 / dgrad / wgrad：cuBLAS（TorchTitan 的 nn.Linear 走 cuBLAS；Megatron + TE 的 bf16 GEMM 也是 cuBLAS）。
    // - KDA backward：cuDNN frontend 的 KDA 训练 kernel（cudnn_frost）；DSA indexer 前向与稀疏 MLA backward：cuDNN DSA
    //   （Megatron-LM 的 cuDNN DSA 后端，indexer 训练时是 bf16）。
    // - Adam / 梯度范数：torch 的 fused Adam 与 foreach norm（FSDP2 / TorchTitan 的默认）。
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
        // GLM-5.3 的 MLA 没有 rope：q absorb / v up 用推理同款的无 rope runner（k=256→n=512、k=512→n=256）。
        // dgrad 是 n、k 对调的同一个 kind，shape 正好是另一个的 forward。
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
        // vLLM --all2all-backend=flashinfer_nvlink_two_sided（原来写的 flashinfer_mnnvl 在 B200 上没有 slot_count 288 的行）。
        .kind::<MoeAlltoallSpec>(&["flashinfer_nvlink_two_sided"])
        .kind::<AllGatherSpec>(&["nccl"])
        .kind::<ReduceScatterSpec>(&["nccl"])
        .kind::<AllReduceSpec>(&["nccl"])
        // 跨节点的组：p2p_inter 的 nccl 曲线（profile.db 里只有 H200 的，见 Glm53FlashTrainDeployment::cross_node_profile_gpu）。
        .kind::<P2pInterSpec>(&["nccl"])
        .kind::<MultiTensorL2normSpec>(&["torch_foreach"])
        .kind::<MultiTensorAdamSpec>(&["torch_fused"])
}

/// FSDP2 的两条通信 stream：参数 all-gather 一条，梯度 reduce-scatter（和 HSDP 的跨副本 all-reduce）一条。
const ALL_GATHER_STREAM: AsyncStream = AsyncStream::new("fsdp_all_gather");
const REDUCE_SCATTER_STREAM: AsyncStream = AsyncStream::new("fsdp_reduce_scatter");

// ───────────────────────── 部署 ─────────────────────────

/// 训练部署。rank 编号：稠密网格 (dense_replicate, dense_fsdp, cp) 里 cp 最内层；专家网格 (expert_fsdp, ep) 里 ep 最内层。
/// 一个组的 rank 跨度（组大小 × 步长）不超过每节点 GPU 数时走 NVLink，否则走 Infiniband。
#[derive(Clone, Debug)]
pub struct Glm53FlashTrainDeployment {
    pub gpu_name: String,
    pub gpus_per_node: u32,
    pub dense_replicate_size: u32,
    pub dense_fsdp_size: u32,
    pub context_parallel_size: u32,
    pub expert_fsdp_size: u32,
    pub expert_parallel_size: u32,
    /// 一条训练序列的长度（全序列，CP 之前）。一个 micro-batch 是一条序列。
    pub sequence_length: u32,
    /// train_step 里一个 step 的 micro-batch 数（梯度累加）。
    pub micro_batch_count: u32,
    /// 分块 cross entropy 每块的 token 数（每 rank）。None 取 Liger 的默认（见 [`liger_cross_entropy_chunk_tokens`]）。
    pub cross_entropy_chunk_tokens: Option<u32>,
    /// 跨节点的组查哪块 GPU 的 `p2p_inter` 曲线，默认 [`op::DEFAULT_CROSS_NODE_PROFILE_GPU`]（"NVIDIA H200"）。跨节点的时间受
    /// 网卡限制（400G，约 48.7 GB/s），GPU 型号不影响；profile.db 里还没有 B200 的跨节点行，B200 实测后改回部署的 GPU。
    pub cross_node_profile_gpu: String,
}

/// 仓库里 GLM-5.3-Flash 的模型配置（`model/config/glm53_flash.json`，路径在编译时按 crate 目录定）。
pub fn repository_model_cfg() -> Result<Glm53FlashModelCfg, String> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config/glm53_flash.json");
    Glm53FlashModelCfg::from_json(&path).map_err(|error| format!("读 {} 失败：{error:?}", path.display()))
}

impl Glm53FlashTrainDeployment {
    /// 默认部署：64 张 B200（每节点 8 张），稠密网格 (dense_replicate, dense_fsdp, cp) = (8, 1, 8)，专家网格 (expert_fsdp, ep)
    /// 由参数给；一个 micro-batch，cross entropy 块大小取 Liger 默认，跨节点曲线用 [`crate::unison::op::DEFAULT_CROSS_NODE_PROFILE_GPU`]。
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

/// Liger-Kernel fused linear cross entropy 的默认块大小（`src/liger_kernel/ops/fused_linear_cross_entropy.py` 的
/// `fused_linear_cross_entropy_forward`：`inc_factor = cdiv(V, H)`，`chunk_size = next_power_of_2(cdiv(BT, inc_factor))`），
/// 让一块 logits [chunk, V] 与输入 [BT, H] 差不多大。GLM-5.3-Flash（V 154880，H 4096）：每 rank 16384 token 时 512，32768 时 1024。
pub fn liger_cross_entropy_chunk_tokens(tokens: u32, vocab: u32, hidden: u32) -> u32 {
    let increase_factor = vocab.div_ceil(hidden);
    tokens.div_ceil(increase_factor).next_power_of_two()
}

impl Glm53FlashTrainDeployment {
    /// 每 rank 一个 micro-batch 的 token 数：序列长度 / cp。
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

    /// 非专家参数的分片组：dense_fsdp × cp。
    pub fn dense_shard_group(&self) -> CommunicationGroup {
        self.group(self.dense_fsdp_size * self.context_parallel_size, 1)
    }

    /// 非专家参数的副本组（跨节点）。
    pub fn dense_replicate_group(&self) -> CommunicationGroup {
        self.group(self.dense_replicate_size, self.dense_fsdp_size * self.context_parallel_size)
    }

    pub fn expert_parallel_group(&self) -> CommunicationGroup {
        self.group(self.expert_parallel_size, 1)
    }

    /// 专家参数的分片组：步长 ep。
    pub fn expert_shard_group(&self) -> CommunicationGroup {
        self.group(self.expert_fsdp_size, self.expert_parallel_size)
    }

    pub fn world_group(&self) -> CommunicationGroup {
        self.group(self.world_size(), 1)
    }

    /// 录制之前能查的条件。
    fn validate(&self, model: &Glm53FlashModelCfg) -> Result<(), String> {
        let expert_world = self.expert_fsdp_size * self.expert_parallel_size;
        if expert_world != self.world_size() {
            return Err(format!("专家网格 {} × {} = {expert_world} 与稠密网格 {} × {} × {} = {} 的 rank 数不同", self.expert_fsdp_size,
                self.expert_parallel_size, self.dense_replicate_size, self.dense_fsdp_size, self.context_parallel_size, self.world_size()));
        }
        if model.n_routed_experts % self.expert_parallel_size != 0 {
            return Err(format!("{} 个专家不能被 EP {} 整除", model.n_routed_experts, self.expert_parallel_size));
        }
        let zigzag_chunks = self.context_parallel_size * super::kda::SEGMENTS_PER_RANK;
        if self.sequence_length % zigzag_chunks != 0 {
            return Err(format!("序列长度 {} 不能被 CP zigzag 的 {zigzag_chunks} 段整除", self.sequence_length));
        }
        if self.sequence_length % model.index_kpool != 0 {
            return Err(format!("序列长度 {} 不能被 indexer 的池大小 {} 整除", self.sequence_length, model.index_kpool));
        }
        if self.micro_batch_count == 0 {
            return Err("一个 step 至少一个 micro-batch".to_string());
        }
        let chunk_tokens = self.cross_entropy_chunk_tokens(model);
        if chunk_tokens == 0 || self.tokens_per_rank() % chunk_tokens != 0 {
            return Err(format!("每 rank 的 {} 个 token 不能按 cross entropy 的块大小 {chunk_tokens} 整除", self.tokens_per_rank()));
        }
        Ok(())
    }
}

/// 一个 micro-batch：一条长 sequence_length 的序列，CP 切成每 rank sequence_length / cp 个 token。
pub fn context_parallel_micro_batch(sequence_length: u32, context_parallel_size: u32) -> IterationBatch {
    let token_count = sequence_length / context_parallel_size;
    IterationBatch {
        token_count,
        padded_token_count: token_count,
        request_count: 1,
        ..Default::default()
    }
}

// ───────────────────────── 层 ─────────────────────────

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

/// 一层 all-gather 之后的完整权重。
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

/// 层内重算之后 backward 要读的张量。
struct LayerSaved {
    attention: AttentionSaved,
    after_attention: Tensor,
    ffn: FfnSaved,
}

/// 一层的完整 fp32 梯度：稠密组的（顺序同 [`TrainLayer::trained_dense_shards`]）和专家组的。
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
    /// 稠密组 all-gather 的分片（含 indexer 的），顺序同 [`gather`](Self::gather) 里重建权重的顺序。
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

    /// 有梯度的稠密分片：dense_shards 去掉 indexer 的。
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

    /// 有梯度的全部分片（optimizer 的参数）。
    pub(super) fn trained_shards(&self) -> Vec<&ShardedParameter> {
        let mut shards = self.trained_dense_shards();
        shards.extend(self.expert_shards());
        shards
    }

    /// FSDP all-gather 这一层：稠密组一次（`{name}.dense_all_gather`），MoE 层专家组再一次（`{name}.expert_all_gather`）。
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
        assert!(dense.next().is_none() && experts.next().is_none(), "all-gather 的输出多于权重");
        LayerWeights { attention, ffn }
    }

    /// FSDP reduce-scatter 这一层的完整 fp32 梯度，累加进分片的梯度缓冲。
    fn reduce_scatter(&self, name: &str, gradients: &LayerGradients, plan: &ShardingPlan) {
        plan.reduce_scatter(&format!("{name}.dense_reduce_scatter"), &gradients.dense, &shard_ids(&self.trained_dense_shards()), plan.dense_group);
        if !gradients.experts.is_empty() {
            plan.reduce_scatter(&format!("{name}.expert_reduce_scatter"), &gradients.experts, &shard_ids(&self.expert_shards()), plan.expert_group);
        }
    }

    /// stream: 4 路 mHC 流 [Tokens, hc_mult, hidden]。返回 (下一层的流, backward 要读的张量)。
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
            _ => unreachable!("attention 的权重与组件不配"),
        };
        // mHC post 字节占位（训练不原地写流）：每 token 读子层输出（hidden·2）和流（hc_mult·hidden·2），写新的流（hc_mult·hidden·2）。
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
            _ => unreachable!("FFN 的权重与组件不配"),
        };
        // 同 attn_mhc_post。
        let output = op::elementwise("ffn_mhc_post", &[ffn_output, after_attention], vec![self.hc_mult.clone(), self.hidden.clone()], DType::Bf16);
        (output, LayerSaved { attention, after_attention, ffn })
    }

    /// 整层重算，再 backward。返回 (层输入（流）的梯度，完整 fp32 梯度)。
    fn backward(&self, weights: &LayerWeights, layer_input: Tensor, output_grad: Tensor) -> (Tensor, LayerGradients) {
        // 重跑整层 forward（含 CP 的状态 / KV all-gather 和 EP 的 all-to-all）。最后一个 mHC post 的输出没有人读，照样发射。
        let (_, saved) = self.forward(weights, layer_input);
        let stream_shape = vec![self.hc_mult.clone(), self.hidden.clone()];

        // FFN 的 mHC post backward 字节占位：子层输出的梯度读流的梯度（hc_mult·hidden·2）、写 hidden·2；流的直通梯度读流的梯度和
        // forward 的流（2·hc_mult·hidden·2，混合系数的梯度要流），写 hc_mult·hidden·2。
        let ffn_output_grad = op::elementwise("ffn_mhc_post.backward.sublayer", &[output_grad], vec![self.hidden.clone()], DType::Bf16);
        let after_attention_direct_grad = op::elementwise("ffn_mhc_post.backward.stream", &[output_grad, saved.after_attention], stream_shape.clone(), DType::Bf16);
        let (ffn_input_grad, mut dense, experts) = match (&self.ffn, &weights.ffn, &saved.ffn) {
            (FfnTrain::Dense(block), FfnWeights::Dense(weights), FfnSaved::Dense(saved)) => {
                let (input_grad, gradients) = block.backward(weights, saved, ffn_output_grad);
                (input_grad, gradients, Vec::new())
            }
            (FfnTrain::Moe(block), FfnWeights::Moe(weights), FfnSaved::Moe(saved)) => block.backward(weights, saved, ffn_output_grad),
            _ => unreachable!("FFN 的权重与组件不配"),
        };
        // mHC pre（混合 + RMSNorm）backward 字节占位：每 token 读子层输入的梯度（hidden·2）、forward 的流和流的直通梯度
        // （各 hc_mult·hidden·2），写流的梯度（hc_mult·hidden·2）。
        let after_attention_grad = op::elementwise("ffn_mhc_pre.backward", &[ffn_input_grad, saved.after_attention, after_attention_direct_grad],
            stream_shape.clone(), DType::Bf16);

        // attention 的 mHC post / pre backward：同 FFN 的。
        let attention_output_grad = op::elementwise("attn_mhc_post.backward.sublayer", &[after_attention_grad], vec![self.hidden.clone()], DType::Bf16);
        let input_direct_grad = op::elementwise("attn_mhc_post.backward.stream", &[after_attention_grad, layer_input], stream_shape.clone(), DType::Bf16);
        let (attention_input_grad, attention_grads) = match (&self.attention, &weights.attention, &saved.attention) {
            (AttentionTrain::Kda(block), AttentionWeights::Kda(weights), AttentionSaved::Kda(saved)) => block.backward(weights, saved, attention_output_grad),
            (AttentionTrain::Dsa(block), AttentionWeights::Dsa(weights), AttentionSaved::Dsa(saved)) => block.backward(weights, saved, attention_output_grad),
            _ => unreachable!("attention 的权重与组件不配"),
        };
        let input_grad = op::elementwise("attn_mhc_pre.backward", &[attention_input_grad, layer_input, input_direct_grad], stream_shape, DType::Bf16);
        let mut gradients = attention_grads;
        gradients.append(&mut dense);
        (input_grad, LayerGradients { dense: gradients, experts })
    }
}

// ───────────────────────── 模型 ─────────────────────────

/// embedding、final norm、lm_head：都是稠密组的分片参数（vocab 154880 不切，FSDP 按元素切）。
pub(super) struct HeadParameters {
    pub(super) embedding: ShardedParameter,
    pub(super) final_norm: ShardedParameter,
    pub(super) lm_head: ShardedParameter,
}

#[derive(Clone, Stash)]
struct HeadSaved {
    /// final norm 的输入（hc_contract 的输出）。
    contracted: Tensor,
    rstd: Tensor,
    /// lm_head 的输入（分块 cross entropy 的 backward 按块重算 logits）。
    normed: Tensor,
    /// 每块 token 的 logsumexp [chunk] fp32：backward 由重算的 logits 和它求 softmax。
    logsumexps: Vec<Tensor>,
    labels: Tensor,
}

/// forward 交给 backward 的全部东西（输出端口 "stash"）。
#[derive(Clone, Stash)]
pub struct ModelStash {
    token_ids: Tensor,
    /// 第 i 个是第 i 层的输入流 [Tokens, hc_mult, hidden] bf16（整层重算）。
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

/// 一个 micro-batch 的 backward 在 reduce-scatter stream 上发出的梯度同步：optimizer 的各段 wait 它们。
struct BackwardHandles {
    /// 第 i 个是第 i 层的梯度同步：reduce-scatter，最后一个 micro-batch 还有接在后面的跨副本 all-reduce（handle 是 all-reduce 的；
    /// 同一条 stream 按顺序执行，等到它也就等到了这层的 reduce-scatter）。
    layers: Vec<AsyncHandle>,
    /// embedding 的 reduce-scatter：一个 micro-batch 里最后发出的（final norm 和 lm_head 的 reduce-scatter 在它之前，
    /// 等到它也就等到了它们）。
    embedding: AsyncHandle,
}

pub(super) struct Glm53FlashTrain {
    pub(super) head: HeadParameters,
    pub(super) layers: Vec<TrainLayer>,
    pub(super) plan: ShardingPlan,
    hidden: Dim,
    hc_mult: Dim,
    vocab: Dim,
    /// 分块 cross entropy：每块的 token 数和块数（录制时 micro-batch 的 token 数已知）。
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

    /// 一个 micro-batch 的 forward。FSDP2 的 prefetch：第 i 层开始时 wait 第 i 层的 all-gather，再在 all-gather stream 上
    /// 发出第 i+1 层的（最后一层发出 final norm 和 lm_head 的），然后算第 i 层；模块结束时 reshard。返回 (stash, 各块的 loss)。
    fn forward_pass(&self) -> (ModelStash, Vec<Tensor>) {
        // Sim 的 DType 没有整数 32 位；token id 和 label 借 Fp32 表示每个 4 字节。
        let token_ids = dsl::input_port(&dsl::layer_qualified_name("token_ids"), vec![Extent::BatchRows(RowCountSource::Tokens)], DType::Fp32, false);
        let labels = dsl::input_port(&dsl::layer_qualified_name("labels"), vec![Extent::BatchRows(RowCountSource::Tokens)], DType::Fp32, false);
        // 序言：embedding 的 all-gather 和第 0 层的 all-gather 先后发在 all-gather stream 上；embedding 只等自己那个，
        // 第 0 层的与 embedding 的计算重叠。
        let (embedding_gather, embedding_table) = dsl::start_async(ALL_GATHER_STREAM, || {
            self.plan.all_gather("embedding.all_gather", &gather_list(&[&self.head.embedding]), self.plan.dense_group)[0]
        });
        let (mut layer_gather, mut weights) = dsl::start_async(ALL_GATHER_STREAM, || self.layers[0].gather("prologue", &self.plan));
        dsl::wait(embedding_gather);
        // embedding 字节占位：每 token 读表的一行 hidden·2、写 hidden·2（op::embedding）。
        let embedded = op::embedding("embedding", token_ids, embedding_table);
        op::reshard_parameters("embedding.reshard", &[embedding_table]);
        // 展开成 4 路流字节占位：每 token 读 hidden·2、写 hc_mult·hidden·2。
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

        let (head_handle, head_weights) = head_gather.expect("最后一层发出了 head 的 all-gather");
        dsl::wait(head_handle);
        let (final_norm, lm_head) = (head_weights[0], head_weights[1]);
        // 4 路流合成一路字节占位：每 token 读 hc_mult·hidden·2、写 hidden·2。
        let contracted = op::elementwise("hc_contract", &[stream], vec![self.hidden.clone()], DType::Bf16);
        let (normed, rstd) = op::rms_norm_with_rstd("final_norm", contracted, final_norm);
        // 分块 cross entropy（Liger fused linear cross entropy 的做法）：每块算 [chunk, vocab] 的 logits 和 loss，只存 logsumexp，
        // 不存 fp32 softmax；backward 按块重算 logits。同一时刻只有一块 logits 活着。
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

    /// 一个 micro-batch 的 backward：完整梯度 reduce-scatter 进分片的 fp32 梯度缓冲。FSDP2 在 backward 结束时
    /// （root 的 post-backward 回调）等 reduce-scatter 完成，所以最后 wait 最后发出的那个（embedding 的）。
    #[program("backward")]
    fn backward(&self, stash: &ModelStash) {
        let handles = self.backward_pass(stash, false);
        dsl::wait(handles.embedding);
    }

    /// 一个 micro-batch 的 backward。prefetch：开始时发出 head 和第 44 层的 all-gather；第 i 层开始时 wait 第 i 层的，再发出
    /// 第 i−1 层的。第 i 层算完后在 reduce-scatter stream 上发出本层的 reduce-scatter（不推迟），不 wait：完整梯度在
    /// reduce-scatter 结束时释放（按时间的内存账里它活到最后一个读它的调用结束）。
    ///
    /// all_reduce_replicas：最后一个 micro-batch 在每层的 reduce-scatter 后面接一次稠密分片梯度的跨副本 all-reduce（HSDP，
    /// 像 DDP 的 bucket；前面的 micro-batch 只累加，不 all-reduce）。all-reduce 和 reduce-scatter 排在同一条 stream 上
    /// （FSDP2 用单独的 all-reduce stream 等 reduce-scatter stream；这里的写法让下一层的 reduce-scatter 排在这次
    /// all-reduce 后面，偏保守）。all-reduce 录在层外：各 micro-batch 的层保持同构，折叠成一份 slot。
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

        // 分块 cross entropy 的 backward：每块重算 logits，由 logsumexp 求 logits 的梯度，dgrad 写进完整的 lm_head 输入梯度
        // （一块块写满，按块的 dgrad 输出存进去的拷贝没有计价），wgrad 累加进完整的 fp32 lm_head 梯度。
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
        let lm_head_grad = lm_head_grad.expect("至少一块");
        let (contracted_grad, final_norm_grad) = op::rms_norm_backward_new_gradient("final_norm.backward", normed_grad, head.contracted, head.rstd, final_norm);
        op::reshard_parameters("head.reshard", &[final_norm, lm_head]);
        let (head_reduce_scatter, ()) = dsl::start_async(REDUCE_SCATTER_STREAM, || {
            self.plan.reduce_scatter("head.dense_reduce_scatter", &[final_norm_grad, lm_head_grad],
                &[self.head.final_norm.shard, self.head.lm_head.shard], self.plan.dense_group)
        });
        // hc_contract backward 字节占位：每 token 读 hidden·2、写 hc_mult·hidden·2。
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
            // 第 0 层的 all-reduce 不在这里发：它后面紧跟着 micro-batch 尾声的层外调用，录在一起会让最后一个 micro-batch 的尾声
            // 与其他 micro-batch 的不同构（多铸一份 slot）。train_step 在 micro-batch 之后发它（只晚了 embedding 的 backward）。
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

        // 尾声：embedding 的 backward 和 reduce-scatter。
        // hc_expand backward 字节占位：每 token 读 hc_mult·hidden·2、写 hidden·2。
        let embedded_grad = op::elementwise("hc_expand.backward", &[stream_grad], vec![self.hidden.clone()], DType::Bf16);
        let table_grad = op::embedding_backward_new_gradient("embedding.backward", embedded_grad, stash.token_ids, vec![self.vocab.clone(), self.hidden.clone()]);
        let (embedding_reduce_scatter, ()) = dsl::start_async(REDUCE_SCATTER_STREAM, || {
            self.plan.reduce_scatter("embedding.reduce_scatter", &[table_grad], &[self.head.embedding.shard], self.plan.dense_group)
        });
        BackwardHandles { layers: layer_handles, embedding: embedding_reduce_scatter }
    }

    /// 一个 step：micro_batch_count 个 micro-batch 依次 forward + backward，然后 optimizer。
    /// - 前面的 micro-batch：backward 结束时 wait 最后发出的 reduce-scatter（FSDP2 的 post-backward 回调），梯度只在分片缓冲里累加；
    /// - 最后一个 micro-batch：每层的 reduce-scatter 后面接跨副本 all-reduce，不在 backward 结束时 wait；head 和 embedding 的
    ///   跨副本 all-reduce 在 backward 之后发出（FSDP2 的 root 模块最后 reduce）；optimizer 的各段各自 wait 自己的梯度同步，
    ///   于是先就绪的层（backward 从第 44 层往回走）的 grad norm 能与后面层的通信重叠。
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
        let mut handles = last_handles.expect("至少一个 micro-batch");
        let head_gradients_ready = if self.replicate_group.rank_count > 1 {
            handles.layers[0] = self.replica_all_reduce("replica_grad_all_reduce", &self.layers[0].trained_dense_shards());
            self.replica_all_reduce("head.replica_grad_all_reduce", &[&self.head.embedding, &self.head.final_norm, &self.head.lm_head])
        } else {
            handles.embedding
        };
        optimizer.step_after_gradient_sync(&handles.layers, head_gradients_ready);
    }

    /// 在 reduce-scatter stream 上发出这些稠密分片梯度的跨副本 all-reduce（HSDP 的 replicate 维），返回 handle。
    fn replica_all_reduce(&self, name: &str, shards: &[&ShardedParameter]) -> AsyncHandle {
        let buffers: Vec<Tensor> = shard_ids(shards).into_iter().map(dsl::parameter_gradient_buffer).collect();
        dsl::start_async(REDUCE_SCATTER_STREAM, || all_reduce_replica_gradients(name, &buffers, self.replicate_group, &self.plan.cross_node_profile_gpu)).0
    }
}

/// 稠密分片梯度的跨副本 all-reduce：副本组跨节点时用 ring over `p2p_inter` 计价，节点内用 L1 `all_reduce`。
fn all_reduce_replica_gradients(name: &str, gradient_buffers: &[Tensor], replicate_group: CommunicationGroup, cross_node_profile_gpu: &str) {
    match replicate_group.fabric {
        Fabric::Infiniband => op::all_reduce_gradients_across_nodes(name, gradient_buffers, replicate_group, cross_node_profile_gpu),
        _ => op::all_reduce_gradients(name, gradient_buffers, replicate_group),
    }
}

// ───────────────────────── optimizer ─────────────────────────

/// 一段参数的 Adam：参数分片和三份 fp32 状态（master、exp_avg、exp_avg_sq，元素数 = 这些分片之和）。
/// 每层一段（加上 embedding / final norm / lm_head 一段）：一个 rank 的全部参数超过 u32（Dim）的范围，multi-tensor kernel
/// 也按 chunk 发射。
struct AdamChunk {
    parameters: Vec<Tensor>,
    optimizer_states: Vec<Tensor>,
}

impl AdamChunk {
    fn new(prefix: &str, parameters: Vec<Tensor>) -> Self {
        let elements: u64 = parameters.iter().map(|parameter| parameter.element_count()).sum();
        let elements = u32::try_from(elements).unwrap_or_else(|_| panic!("{prefix}：{elements} 个参数超过 Dim（u32）的范围"));
        let optimizer_states = ["master", "exp_avg", "exp_avg_sq"].iter()
            .map(|name| dsl::optimizer_state(&format!("{prefix}optimizer.{name}"), Dim::lit(elements)))
            .collect();
        AdamChunk { parameters, optimizer_states }
    }
}

struct AdamOptimizerBlock {
    /// 第 i 个是第 i 层的。
    layers: Vec<AdamChunk>,
    head: AdamChunk,
    /// 跨副本 all-reduce 的稠密梯度（有梯度的非专家分片）。专家分片没有副本：每个 (expert_fsdp, ep) 位置只有一个 rank。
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

    /// 每个 step 一次，在所有 micro-batch 的 backward 之后（单独的程序：梯度同步已在 backward 程序里结束）。
    #[program("optimizer")]
    fn step(&self) {
        // HSDP：稠密分片的梯度跨副本求和，一次调用，不与别的重叠。
        let replicated_buffers: Vec<Tensor> = self.replicated_parameters.iter().map(|parameter| dsl::parameter_gradient_buffer(*parameter)).collect();
        all_reduce_replica_gradients("replica_grad_all_reduce", &replicated_buffers, self.replicate_group, &self.cross_node_profile_gpu);
        let mut squared_norms: Vec<Tensor> = self.layers.iter().enumerate()
            .map(|(index, chunk)| dsl::in_layer(index, || op::multi_tensor_l2norm("grad_norm", &chunk.parameters)))
            .collect();
        squared_norms.push(op::multi_tensor_l2norm("head.grad_norm", &self.head.parameters));
        // 各段的平方范数拼成一个小包，全部 rank 求和一次。
        let norm = op::all_reduce_scalars("grad_norm_all_reduce", &squared_norms, self.world_group);
        for (index, chunk) in self.layers.iter().enumerate() {
            dsl::in_layer(index, || op::multi_tensor_adam("adam", &chunk.parameters, &chunk.optimizer_states, norm));
        }
        op::multi_tensor_adam("head.adam", &self.head.parameters, &self.head.optimizer_states, norm);
    }

    /// train_step 里的 optimizer：各段的 grad norm 先 wait 自己那段的梯度同步（layer_handles[i] 是第 i 层的，head_handle 是
    /// embedding / final norm / lm_head 的），按梯度就绪的顺序（第 44 层 → 第 0 层 → head）排，先就绪的段与后面的通信重叠。
    /// 梯度范数要全部段，所以 Adam 在范数的 all-reduce 之后，不与通信重叠。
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

// ───────────────────────── 接到 Sim ─────────────────────────

/// 一层每个 micro-batch 的通信字节（每 rank）。
#[derive(Clone, Debug)]
pub struct LayerCommunication {
    /// 稠密组 all-gather 的完整权重 bf16 字节（forward 和 backward 各一次）。
    pub dense_gather_bytes: u64,
    /// 专家组 all-gather 的完整权重 bf16 字节（forward 和 backward 各一次）。
    pub expert_gather_bytes: u64,
    /// 稠密组 reduce-scatter 的完整 fp32 梯度字节（backward 一次）。
    pub dense_reduce_scatter_bytes: u64,
    /// 专家组 reduce-scatter 的完整 fp32 梯度字节（backward 一次）。
    pub expert_reduce_scatter_bytes: u64,
    pub is_moe: bool,
}

/// 编译好的训练模型：四个程序（forward、backward、optimizer 各一个 micro-batch / 一步；train_step 是整个 step）和录制结果（给 `unison::report` 做检查和内存账）。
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

/// 均匀路由：本 rank 的 288 / ep 个专家每个 1e6 / 288 ppm。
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
        // 切分不整除时不录程序（all-gather 会因元素数对不上而 panic），由下面报错。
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
            reason: format!("FSDP 切分不整除（{} 个参数）：{} 等", sharding_errors.len(), shown.join("；")) });
    }
    let (stash, layer_communication) = recorded.into_inner().expect("录制走完了");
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
    /// 整个 step（micro_batch_count 个 micro-batch 的 forward + backward，再 optimizer）：用 `schedule` 按 stream 排时间。
    pub fn train_step_program(&self) -> &CompiledProgram {
        &self.train_step
    }
    pub fn recording(&self) -> &Recording {
        &self.recording
    }
    pub fn stash(&self) -> &ModelStash {
        &self.stash
    }
    /// 分块 cross entropy 每块的 token 数（每 rank）。
    pub fn cross_entropy_chunk_tokens(&self) -> u32 {
        self.cross_entropy_chunk_tokens
    }
    /// 这个部署的一个 micro-batch。
    pub fn micro_batch(&self) -> IterationBatch {
        context_parallel_micro_batch(self.deployment.sequence_length, self.deployment.context_parallel_size)
    }
}

#[cfg(test)]
pub(super) fn backend_defaults_for_tests() -> BackendDefaults {
    backend_defaults()
}
