//! 整个网络：prologue（embedding、第 0 层的输入 norm）→ 层 → epilogue（LM head、按 batch 切的采样）→ draft。

use std::ops::Range;

use crate::arch::ergo_vllm_mxfp4_tp_attn_ep_moe_dspark::{ErgoModelCfg, ErgoParallel, KV_BLOCK_TOKENS};
use crate::common::Fabric;
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::expert_placement::SlotPlacement;
use crate::timing::Dim;
use crate::unison::batch::RowCountSource;
use crate::unison::dsl::{self, Approximation, program, Extent, Tensor};
use crate::unison::model::dspark_draft::DsparkDraft;
use crate::unison::op::{self, CommunicationGroup, ExpertGroup, ExpertParallelGroup, GemmOutput, RowsPerRank, SandwichNormWeights};

use super::attention::AttentionBlock;
use super::batch::{has_rows, LOGITS_ROWS, SAMPLED_REQUESTS, SAMPLED_ROWS, SHARD_ROWS};
use super::ffn::{DenseMlpBlock, MegaMoeBlock};

/// 录制时已知的部署：组的大小、profile 网格的上限。
#[derive(Clone)]
pub struct Deployment {
    pub model: ErgoModelCfg,
    pub tensor_parallel_size: u32,
    pub data_parallel_size: u32,
    /// 一个 decode 请求一次跑几行（k + 1）。
    pub rows_per_request: u32,
    pub kv_block_tokens: u32,
    pub hidden: Dim,
    pub row_group: ExpertParallelGroup,
}

impl Deployment {
    pub fn new(model: &ErgoModelCfg, parallel: &ErgoParallel) -> Self {
        let tensor_parallel_size = u32::from(parallel.tp_size);
        Deployment {
            model: model.clone(),
            tensor_parallel_size,
            data_parallel_size: u32::from(parallel.dp_size),
            rows_per_request: parallel.draft_tokens + 1,
            kv_block_tokens: KV_BLOCK_TOKENS,
            hidden: Dim::param("hidden", model.hidden_size),
            row_group: ExpertParallelGroup {
                rank_count: tensor_parallel_size,
                // 组内通信总走 NVLink；原 arch 也不看 `parallel.ep_fabric`。
                fabric: Fabric::Nvlink,
                max_total_tokens: parallel.max_step_rows().next_multiple_of(tensor_parallel_size),
                extra_total_tokens: Vec::new(),
                max_rank_tokens_per_launch: None,
            },
        }
    }

    pub fn group(&self) -> CommunicationGroup {
        CommunicationGroup { rank_count: self.tensor_parallel_size, fabric: self.row_group.fabric }
    }
}

/// 一个投影组的两条流，行都分在组内各 rank 上 [SHARD_ROWS, hidden]：fp32 的残差流，和已经归一化、舍入到 bf16 的下一个子层的输入
/// （子层算完之后、夹心 norm 之前，hidden 是子层的输出）。
#[derive(Clone, Copy)]
pub struct GroupStream {
    pub residual: Tensor,
    pub hidden: Tensor,
}

/// 子层后面的夹心 norm。
pub struct SandwichNorm(SandwichNormWeights);

impl SandwichNorm {
    pub fn new(name: &str, deployment: &Deployment) -> Self {
        let weight = |part: &str| dsl::parameter(&format!("{name}.{part}"), vec![deployment.hidden.clone()], DType::Fp32);
        SandwichNorm(SandwichNormWeights {
            post_norm: weight("post_norm"),
            branch_coefficient: weight("branch_coefficient"),
            residual_coefficient: weight("residual_coefficient"),
            next_norm: weight("next_norm"),
        })
    }

    /// 进来的 hidden 是子层输出，出去的是下一个子层的输入。
    pub fn forward(&self, name: &str, stream: GroupStream) -> GroupStream {
        let (residual, hidden) = op::sandwich_gated_residual_rms_norm(name, stream.hidden, stream.residual, self.0);
        GroupStream { residual, hidden }
    }
}

enum Ffn {
    Dense(DenseMlpBlock),
    Moe(MegaMoeBlock),
}

struct DecoderLayer {
    attention: AttentionBlock,
    ffn: Ffn,
}

impl DecoderLayer {
    fn forward(&self, streams: &[GroupStream]) -> Vec<GroupStream> {
        match &self.ffn {
            // 各组接着自己的 attention 跑 MLP，不等别的组。
            Ffn::Dense(mlp) => per_group(streams.len(), |group| mlp.forward(self.attention.forward(streams[group]))),
            Ffn::Moe(moe) => moe.forward(&per_group(streams.len(), |group| self.attention.forward(streams[group]))),
        }
    }
}

/// 各投影组同时跑，墙钟取最慢的；没有行的组写零。
fn per_group<Output>(groups: usize, region: impl Fn(usize) -> Output) -> Vec<Output> {
    dsl::per_rank_with_local_batch(groups as u32, |group| dsl::when(&has_rows(RowCountSource::PaddedTokens), || region(group as usize)))
}

struct Prologue {
    embedding: Tensor,
    input_norm: Tensor,
}

/// 整个网络，或者流水线一个 stage 持有的连续一段层。
pub struct Ergo {
    deployment: Deployment,
    /// 第一层在 checkpoint 里的编号。
    first_layer: usize,
    layers: Vec<DecoderLayer>,
    /// 持有第 0 层的那段才有。
    prologue: Option<Prologue>,
    /// 持有最后一层的那段才有。
    lm_head: Option<Tensor>,
    num_aux_layers: u32,
    draft: Option<DsparkDraft>,
}

impl Ergo {
    /// draft: draft 模型，和它读 target 几层的隐状态。
    pub fn new(deployment: Deployment, demand: &ExpertDemand, layer_range: Range<u32>, draft: Option<(DsparkDraft, u32)>) -> Self {
        let model = &deployment.model;
        let experts = ExpertGroup {
                swiglu_limit: None,
            rank_count: deployment.tensor_parallel_size * deployment.data_parallel_size,
            num_experts: model.num_experts,
            experts_per_token: model.num_experts_per_tok,
            intermediate: Dim::param("moe_intermediate", model.moe_intermediate_size),
            scoring: "sigmoid".to_string(),
            demand: demand.clone(),
            placement: SlotPlacement::Contiguous,
            skew_demand: None,
            max_rows_per_rank: deployment.row_group.max_total_tokens / deployment.tensor_parallel_size,
        };
        let layers = (layer_range.start as usize..layer_range.end as usize)
            .map(|layer| DecoderLayer {
                attention: AttentionBlock::new(layer, &deployment),
                ffn: if layer < model.num_dense_blocks as usize {
                    Ffn::Dense(DenseMlpBlock::new(layer, &deployment))
                } else {
                    Ffn::Moe(MegaMoeBlock::new(layer, &deployment, &experts))
                },
            })
            .collect();
        let vocab_shard = Dim::param("vocab", model.vocab_size) / Dim::param("tp", deployment.tensor_parallel_size);
        let vocab_weight = |name: &str, dtype: DType| dsl::parameter(name, vec![vocab_shard.clone(), deployment.hidden.clone()], dtype);
        let (draft, num_aux_layers) = draft.map_or((None, 0), |(draft, num_aux_layers)| (Some(draft), num_aux_layers));
        Ergo {
            first_layer: layer_range.start as usize,
            layers,
            prologue: (layer_range.start == 0).then(|| Prologue {
                embedding: vocab_weight("embedding.weight", DType::Fp32),
                input_norm: dsl::parameter("layers.0.attention_norm.weight", vec![deployment.hidden.clone()], DType::Fp32),
            }),
            lm_head: (layer_range.end == model.num_hidden_layers).then(|| vocab_weight("lm_head.weight", DType::Bf16)),
            num_aux_layers,
            draft,
            deployment,
        }
    }

    #[program("forward")]
    pub fn forward(&self) {
        let groups = self.deployment.data_parallel_size as usize;
        let mut streams = match &self.prologue {
            Some(prologue) => per_group(groups, |_| self.embed(prologue)),
            None => (0..groups).map(|group| self.receive_stream(group)).collect(),
        };
        for (index, layer) in self.layers.iter().enumerate() {
            streams = dsl::in_layer(self.first_layer + index, || layer.forward(&streams));
        }
        let Some(lm_head) = self.lm_head else {
            // 下一个 stage 要的就是这两条流；每 token 的传输字节数由这两个端口算（`pipeline`）。
            dsl::output_port("residual", streams.iter().map(|stream| stream.residual).collect());
            dsl::output_port("hidden", streams.iter().map(|stream| stream.hidden).collect());
            return;
        };
        let aux_hidden = self.draft.as_ref().map(|_| per_group(groups, |group| self.gather_aux_hidden(streams[group])));
        dsl::output_port("tokens", per_group(groups, |group| self.sample(lm_head, streams[group])));
        if let (Some(draft), Some(aux_hidden)) = (&self.draft, aux_hidden) {
            dsl::output_port("draft_tokens", per_group(groups, |group| draft.forward(aux_hidden[group])));
        }
    }

    /// 上一个 stage 送来的两条流（传输由 stage worker 计）。
    fn receive_stream(&self, group: usize) -> GroupStream {
        let receive = |what: &str, dtype: DType| {
            let shape = vec![Extent::BatchRows(SHARD_ROWS), Extent::Fixed(self.deployment.hidden.clone())];
            dsl::input_port(&format!("group{group}.{what}"), shape, dtype, false)
        };
        GroupStream { residual: receive("residual", DType::Fp32), hidden: receive("hidden", DType::Bf16) }
    }

    /// 词表按 rank 切：查到的 fp32 部分和 reduce-scatter 到各 rank 的残差行上，再归一化成第 0 层的输入。
    fn embed(&self, prologue: &Prologue) -> GroupStream {
        let group = &self.deployment.row_group;
        let token_ids = dsl::input_port("token_ids", vec![Extent::BatchRows(RowCountSource::PaddedTokens), Extent::Fixed(Dim::lit(2))], DType::Fp32, false);
        let embedded = op::embedding_with_token_ids("embed_lookup", token_ids, prologue.embedding);
        let priced_as_bf16 = Approximation::PriceOnly("no conversion happens: embed_rs and l0_in_norm work on fp32 rows, but only bf16 is measured");
        let embedded = op::approximate_dtype("embedded", embedded, DType::Bf16, priced_as_bf16);
        let shard = if group.rank_count == 1 {
            dsl::view_with_rows(embedded, SHARD_ROWS, "embedded_shard")
        } else {
            op::row_reduce_scatter("embed_rs", embedded, RowsPerRank::Even(SHARD_ROWS), SHARD_ROWS, group)
        };
        GroupStream {
            residual: op::approximate_dtype("residual", shard, DType::Fp32, priced_as_bf16),
            hidden: op::rms_norm("l0_in_norm", shard, prologue.input_norm, None),
        }
    }

    /// draft 读的几层残差流，舍入到 bf16 后收齐到组里每个 rank：[Tokens, num_aux_layers·hidden]。
    fn gather_aux_hidden(&self, stream: GroupStream) -> Tensor {
        let group = &self.deployment.row_group;
        let rounded = op::approximate_dtype("aux_residual", stream.residual, DType::Bf16, Approximation::PriceOnly("the rounding to bf16 is not priced"));
        let gathered = if group.rank_count == 1 {
            rounded
        } else {
            op::repeat("aux_gather", self.num_aux_layers, || op::row_all_gather("row_all_gather", &[rounded], RowsPerRank::Even(SHARD_ROWS), RowCountSource::PaddedTokens, group))
        };
        let all_layers = self.deployment.hidden.clone() * self.num_aux_layers;
        op::approximate_view("aux_hidden", gathered, vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(all_layers)], DType::Bf16,
            Approximation::Undefined("stands for the rows of num_aux_layers different layers side by side; the recording gathers one layer that many times"))
    }

    /// 按词表切的 LM head，再按 batch 切的采样：all-to-all 把 [L, V/tp] 换成 [L/tp, V]，各自采样，收齐 token id。
    /// 最后的 norm 就是最后一层夹心 norm 写出的 hidden。
    fn sample(&self, lm_head: Tensor, stream: GroupStream) -> Tensor {
        let deployment = &self.deployment;
        let group = &deployment.row_group;
        let has_tensor_parallel = group.rank_count > 1;
        let rows = if has_tensor_parallel {
            op::row_all_gather("final_ag", &[stream.hidden], RowsPerRank::Even(SHARD_ROWS), RowCountSource::PaddedTokens, group)
        } else {
            stream.hidden
        };
        dsl::when(&has_rows(LOGITS_ROWS), || {
            let logits = op::gemm("lm_head", dsl::view_with_rows(rows, LOGITS_ROWS, "logits_input"), lm_head.transposed(), GemmOutput::New);
            let sharded = if has_tensor_parallel { op::elementwise("batch_sharded_all_to_all", &[logits], vec![logits.last_dim()], DType::Bf16) } else { logits };
            let vocab = Dim::param("vocab", deployment.model.vocab_size);
            let own_shape = vec![Extent::BatchRows(SAMPLED_ROWS), Extent::Fixed(vocab)];
            let own_logits = if has_tensor_parallel {
                op::approximate_view("own_logits", sharded, own_shape, DType::Bf16,
                    Approximation::Undefined("batch_sharded_all_to_all turns [logit rows, vocab / tp] into [logit rows / tp, vocab]; it is recorded as a copy of its own rows"))
            } else {
                op::reshape("own_logits", sharded, own_shape)
            };
            // 一个 int64 token id：两个 4 字节的列。
            let sampled = op::elementwise("batch_sharded_sample", &[own_logits], vec![Dim::lit(2)], DType::Fp32);
            if !has_tensor_parallel {
                return sampled;
            }
            // 每个请求汇报 k + 1 个 token id 和两个计数，都是 int64。
            let report_width = Dim::lit(2 * (deployment.rows_per_request + 2));
            let report = op::approximate_view("request_report", sampled, vec![Extent::BatchRows(SAMPLED_REQUESTS), Extent::Fixed(report_width.clone())], DType::Fp32,
                Approximation::Undefined("each request reports its accepted tokens and two counts; how they are made from the sampled ids is not recorded"));
            op::elementwise("batch_sharded_gather", &[report], vec![report_width], DType::Fp32)
        })
    }
}
