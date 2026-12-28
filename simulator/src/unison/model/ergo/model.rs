//! The whole network: prologue (embedding, layer 0's input norm) → layers → epilogue (LM head, sampling split by batch) → draft.

use std::ops::Range;

use crate::unison::model::ergo::config::{ErgoModelCfg, ErgoParallel, KV_BLOCK_TOKENS};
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

/// What recording knows of the deployment: group sizes and the ends of the profile grids.
#[derive(Clone)]
pub struct Deployment {
    pub model: ErgoModelCfg,
    pub tensor_parallel_size: u32,
    pub data_parallel_size: u32,
    /// Rows one decode request runs at a time (k + 1).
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
                // Collectives inside the group always use NVLink; `parallel.ep_fabric` is not read.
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

/// A projection group's two streams, rows split over its ranks [SHARD_ROWS, hidden]: the fp32 residual stream, and the next sublayer's
/// input, already normalized and rounded to bf16 (between a sublayer and its sandwich norm, hidden is the sublayer's output).
#[derive(Clone, Copy)]
pub struct GroupStream {
    pub residual: Tensor,
    pub hidden: Tensor,
}

/// The sandwich norm after a sublayer.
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

    /// hidden comes in as the sublayer's output and goes out as the next sublayer's input.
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
            // Each group runs its MLP right after its own attention, without waiting for the others.
            Ffn::Dense(mlp) => per_group(streams.len(), |group| mlp.forward(self.attention.forward(streams[group]))),
            Ffn::Moe(moe) => moe.forward(&per_group(streams.len(), |group| self.attention.forward(streams[group]))),
        }
    }
}

/// The projection groups run at the same time and the slowest sets the wall time; a group without rows writes zero.
fn per_group<Output>(groups: usize, region: impl Fn(usize) -> Output) -> Vec<Output> {
    dsl::per_rank_with_local_batch(groups as u32, |group| dsl::when(&has_rows(RowCountSource::PaddedTokens), || region(group as usize)))
}

struct Prologue {
    embedding: Tensor,
    input_norm: Tensor,
}

/// The whole network, or the run of layers one pipeline stage holds.
pub struct Ergo {
    deployment: Deployment,
    /// The first layer's index in the checkpoint.
    first_layer: usize,
    layers: Vec<DecoderLayer>,
    /// Only in the run that holds layer 0.
    prologue: Option<Prologue>,
    /// Only in the run that holds the last layer.
    lm_head: Option<Tensor>,
    num_aux_layers: u32,
    draft: Option<DsparkDraft>,
}

impl Ergo {
    /// draft: the draft model, and how many target layers' hidden states it reads.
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
            // The next stage needs exactly these two streams; bytes sent per token are computed from these ports (`pipeline`).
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

    /// The two streams from the previous stage (the stage worker counts the transfer).
    fn receive_stream(&self, group: usize) -> GroupStream {
        let receive = |what: &str, dtype: DType| {
            let shape = vec![Extent::BatchRows(SHARD_ROWS), Extent::Fixed(self.deployment.hidden.clone())];
            dsl::input_port(&format!("group{group}.{what}"), shape, dtype, false)
        };
        GroupStream { residual: receive("residual", DType::Fp32), hidden: receive("hidden", DType::Bf16) }
    }

    /// The vocabulary is split by rank: looked-up fp32 parts are reduce-scattered to the ranks' residual rows, then normed for layer 0.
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

    /// The residual streams of the layers the draft reads, rounded to bf16 and gathered on every rank: [Tokens, num_aux_layers·hidden].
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

    /// LM head split by vocabulary, sampling split by batch: an all-to-all turns [L, V/tp] into [L/tp, V], each rank samples, and the token
    /// ids are gathered. The final norm is the hidden that the last layer's sandwich norm wrote.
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
            // One int64 token id: two 4-byte columns.
            let sampled = op::elementwise("batch_sharded_sample", &[own_logits], vec![Dim::lit(2)], DType::Fp32);
            if !has_tensor_parallel {
                return sampled;
            }
            // Each request reports k + 1 token ids and two counts, all int64.
            let report_width = Dim::lit(2 * (deployment.rows_per_request + 2));
            let report = op::approximate_view("request_report", sampled, vec![Extent::BatchRows(SAMPLED_REQUESTS), Extent::Fixed(report_width.clone())], DType::Fp32,
                Approximation::Undefined("each request reports its accepted tokens and two counts; how they are made from the sampled ids is not recorded"));
            op::elementwise("batch_sharded_gather", &[report], vec![report_width], DType::Fp32)
        })
    }
}
