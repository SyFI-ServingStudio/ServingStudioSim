//! The whole network: prologue (embedding) → layers → epilogue (LM head, batch-sharded sampling) → draft.

use std::ops::Range;

use crate::contract::PrefixRedistribution;
use crate::contract::kv_layout::KvCachePart;
use crate::unison::model::minimax_m4::config::{AttentionPlacement, MinimaxM4ModelCfg, MinimaxM4Parallel};
use crate::common::Fabric;
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::Dim;
use crate::unison::batch::RowCountSource;
use crate::unison::dsl::{self, Approximation, program, Extent, Tensor};
use crate::unison::model::dspark_draft::DsparkDraft;
use crate::unison::op::{self, CommunicationGroup, ExpertGroup, GemmOutput, ExpertParallelGroup, RowsPerRank};

use super::attention::Msa2AttentionBlock;
use super::batch::{has_rows, LOGITS_ROWS, REDISTRIBUTED_PREFIXES, SAMPLED_REQUESTS, SAMPLED_ROWS, SHARD_ROWS};
use super::ffn::{DenseMlpBlock, MegaMoeBlock};
use super::host_kv::HostKv;

/// The deployment as known when recording: group sizes, widths on one rank, limits of the profile grid.
#[derive(Clone)]
pub struct Deployment {
    pub model: MinimaxM4ModelCfg,
    pub parallel: MinimaxM4Parallel,
    pub tensor_parallel_size: u32,
    pub data_parallel_size: u32,
    pub expert_parallel_size: u32,
    pub rows_per_request: u32,
    pub hidden: Dim,
    /// Heads of the q and o projections on one rank.
    pub heads_per_rank: Dim,
    pub row_group: ExpertParallelGroup,
    /// The K/V cache in host memory (`hisparse_*`); None keeps it on the GPU.
    pub host_kv: Option<HostKv>,
}

impl Deployment {
    pub fn new(model: &MinimaxM4ModelCfg, parallel: &MinimaxM4Parallel, host_kv: Option<HostKv>) -> Self {
        let (tensor_parallel_size, data_parallel_size) = (u32::from(parallel.tp_size), u32::from(parallel.dp_size));
        let context_parallel = parallel.attention == AttentionPlacement::ContextParallel;
        // Most rows of a projection group in one step: a DP group's budget, or its share of the single context-parallel batch.
        // Request-owned attention gathers the rows of every owner, each with its own budget.
        let group_budget = match parallel.attention {
            AttentionPlacement::ContextParallel => parallel.max_step_rows().div_ceil(data_parallel_size),
            AttentionPlacement::RequestOwned => parallel.max_step_rows() * tensor_parallel_size,
            AttentionPlacement::HeadParallel | AttentionPlacement::DecodeContextParallel { .. } => parallel.max_step_rows(),
        };
        let max_total_tokens = group_budget.next_multiple_of(tensor_parallel_size);
        Deployment {
            model: model.clone(),
            parallel: parallel.clone(),
            tensor_parallel_size,
            data_parallel_size,
            expert_parallel_size: tensor_parallel_size * data_parallel_size,
            rows_per_request: parallel.draft_tokens + 1,
            hidden: Dim::param("hidden", model.hidden_size),
            heads_per_rank: Dim::param("heads", model.num_attention_heads) / Dim::param("tp", tensor_parallel_size),
            row_group: ExpertParallelGroup {
                rank_count: tensor_parallel_size,
                fabric: Fabric::Nvlink,
                max_total_tokens,
                // Full chunks give every rank the same rows, so their total can fall between standard grid points.
                extra_total_tokens: context_parallel.then_some(max_total_tokens).into_iter().collect(),
                max_rank_tokens_per_launch: None,
            },
            host_kv,
        }
    }

    pub fn group(&self) -> CommunicationGroup {
        CommunicationGroup { rank_count: self.tensor_parallel_size, fabric: self.row_group.fabric }
    }

    /// How the residual stream is spread over the group's ranks: split evenly, or each rank with its own requests or range.
    pub fn rows_per_rank(&self) -> RowsPerRank {
        match self.parallel.attention {
            AttentionPlacement::HeadParallel | AttentionPlacement::DecodeContextParallel { .. } => RowsPerRank::Even(SHARD_ROWS),
            AttentionPlacement::RequestOwned | AttentionPlacement::ContextParallel => RowsPerRank::RankBatches(RowCountSource::PaddedTokens),
        }
    }

    /// Most rows one EP rank brings to the MoE.
    pub fn max_expert_rank_rows(&self) -> u32 {
        match self.parallel.attention {
            AttentionPlacement::RequestOwned => self.parallel.max_step_rows(),
            _ => self.row_group.max_total_tokens / self.tensor_parallel_size,
        }
    }
}

/// One projection group's residual stream. The previous sublayer's output is not yet added; the next sublayer's norm does that.
#[derive(Clone, Copy)]
pub struct GroupStream {
    pub residual: Tensor,
    pub sublayer_output: Tensor,
}

enum Ffn {
    Dense(DenseMlpBlock),
    Moe(MegaMoeBlock),
}

struct DecoderLayer {
    attention: Msa2AttentionBlock,
    ffn: Ffn,
}

impl DecoderLayer {
    fn forward(&self, streams: &[GroupStream]) -> Vec<GroupStream> {
        let attended = self.attention.forward(streams);
        let with_output = |outputs: Vec<Tensor>| -> Vec<GroupStream> {
            streams.iter().zip(outputs).map(|(stream, sublayer_output)| GroupStream { residual: stream.residual, sublayer_output }).collect()
        };
        match &self.ffn {
            Ffn::Dense(mlp) => with_output(mlp.forward(&attended)),
            Ffn::Moe(moe) => with_output(moe.forward(&with_output(attended))),
        }
    }
}

struct OutputHead {
    final_norm: Tensor,
    lm_head: Tensor,
}

/// The whole network, or the contiguous layers one pipeline stage holds.
pub struct MinimaxM4 {
    deployment: Deployment,
    /// The first layer's index in the checkpoint.
    first_layer: usize,
    layers: Vec<DecoderLayer>,
    /// Only in the part that holds layer 0.
    embedding: Option<Tensor>,
    /// Only in the part that holds the last layer.
    head: Option<OutputHead>,
    num_aux_layers: u32,
    draft: Option<DsparkDraft>,
    /// The cache parts copied to every rank when the deployment redistributes prefixes ([`MinimaxM4Parallel::prefix_redistribution`]).
    redistributed_cache: Option<Vec<KvCachePart>>,
}

/// DeepGEMM's mega gate supports only `sqrtsoftplus`, which stands for M4's `sigmoid`: the GEMM, top-k and slot mapping are the same,
/// only the per-logit score differs.
fn gate_scoring(scoring: &str) -> String {
    if scoring == "sigmoid" { "sqrtsoftplus".to_string() } else { scoring.to_string() }
}

impl MinimaxM4 {
    pub fn new(deployment: Deployment, demand: &ExpertDemand, layer_range: Range<u32>, num_aux_layers: u32, draft: Option<DsparkDraft>, redistributed_cache: Option<Vec<KvCachePart>>) -> Self {
        let model = &deployment.model;
        let experts = ExpertGroup {
                swiglu_limit: None,
            rank_count: deployment.expert_parallel_size,
            num_experts: model.n_routed_experts,
            experts_per_token: model.num_experts_per_tok,
            intermediate: Dim::param("moe_intermediate", model.moe_intermediate_size),
            scoring: gate_scoring(&model.scoring_func),
            demand: demand.clone(),
            placement: deployment.parallel.expert_placement,
            skew_demand: None,
            max_rows_per_rank: deployment.max_expert_rank_rows(),
        };
        let layers = (layer_range.start as usize..layer_range.end as usize)
            .map(|layer| {
                let is_dense = layer < model.num_dense_layers() as usize;
                DecoderLayer {
                    attention: Msa2AttentionBlock::new(layer, &deployment, is_dense),
                    ffn: if is_dense {
                        Ffn::Dense(DenseMlpBlock::new(layer, &deployment))
                    } else {
                        Ffn::Moe(MegaMoeBlock::new(layer, &deployment, &experts))
                    },
                }
            })
            .collect();
        let vocab_shard = Dim::param("vocab", model.vocab_size) / Dim::param("tp", deployment.tensor_parallel_size);
        let vocab_weight = |name: &str| dsl::parameter(name, vec![vocab_shard.clone(), deployment.hidden.clone()], DType::Bf16);
        MinimaxM4 {
            first_layer: layer_range.start as usize,
            layers,
            embedding: (layer_range.start == 0).then(|| vocab_weight("embedding.weight")),
            head: (layer_range.end == model.num_hidden_layers).then(|| OutputHead {
                final_norm: dsl::parameter("final_norm.weight", vec![deployment.hidden.clone()], DType::Bf16),
                lm_head: vocab_weight("lm_head.weight"),
            }),
            num_aux_layers,
            draft,
            redistributed_cache,
            deployment,
        }
    }

    #[program("forward")]
    pub fn forward(&self) {
        let deployment = &self.deployment;
        if let Some(cache) = &self.redistributed_cache {
            dsl::on_batch(REDISTRIBUTED_PREFIXES, || match deployment.parallel.prefix_redistribution() {
                PrefixRedistribution::None => {}
                PrefixRedistribution::WholePrefix => {
                    let ranks = CommunicationGroup { rank_count: deployment.expert_parallel_size, fabric: deployment.row_group.fabric };
                    op::broadcast_prefixes("prefix_broadcast", cache, ranks);
                }
                PrefixRedistribution::TierReads => op::all_gather_prefixes("tier_read_all_gather", cache, deployment.group()),
            });
        }
        let mut streams = match self.embedding {
            Some(embedding) => self.per_group(|_| self.embed(embedding)),
            None => self.receive_streams(),
        };
        for (index, layer) in self.layers.iter().enumerate() {
            streams = dsl::in_layer(self.first_layer + index, || layer.forward(&streams));
        }
        let Some(head) = &self.head else {
            dsl::output_port("residual", streams.iter().map(|stream| stream.residual).collect());
            dsl::output_port("sublayer_output", streams.iter().map(|stream| stream.sublayer_output).collect());
            return;
        };
        let aux_hidden = self.draft.as_ref().map(|_| self.per_group(|group| self.gather_aux_hidden(streams[group])));
        let tokens = self.per_group(|group| self.sample(head, streams[group]));
        dsl::output_port("tokens", tokens);
        if let (Some(draft), Some(aux_hidden)) = (&self.draft, aux_hidden) {
            dsl::output_port("draft_tokens", self.per_group(|group| draft.forward(aux_hidden[group])));
        }
        if let Some(host_kv) = &deployment.host_kv {
            // The ranks of a head-parallel group copy the same blocks, each over its own link; an owner copies its own requests'.
            let owners = if deployment.parallel.attention == AttentionPlacement::RequestOwned { deployment.tensor_parallel_size } else { 1 };
            dsl::per_rank_with_local_batch(deployment.data_parallel_size, |_group| {
                if owners == 1 {
                    host_kv.price_copies(deployment.rows_per_request);
                } else {
                    dsl::per_rank_with_local_batch(owners, |_owner| host_kv.price_copies(deployment.rows_per_request));
                }
            });
        }
    }

    /// The projection groups run at the same time and wall time is the slowest one's; a group with no rows writes zero.
    fn per_group<Output>(&self, region: impl Fn(usize) -> Output) -> Vec<Output> {
        dsl::per_rank_with_local_batch(self.deployment.data_parallel_size, |group| dsl::when(&has_rows(RowCountSource::PaddedTokens), || region(group as usize)))
    }

    /// The residual stream and the FFN output not yet added to it, from the previous stage (the stage worker prices the transfer).
    fn receive_streams(&self) -> Vec<GroupStream> {
        (0..self.deployment.data_parallel_size)
            .map(|group| {
                let receive = |what: &str| {
                    dsl::input_port(&format!("group{group}.{what}"), vec![Extent::BatchRows(SHARD_ROWS), Extent::Fixed(self.deployment.hidden.clone())], DType::Bf16, false)
                };
                GroupStream { residual: receive("residual"), sublayer_output: receive("sublayer_output") }
            })
            .collect()
    }

    /// The vocabulary is split over the ranks: the looked-up parts are reduce-scattered to each rank's residual rows.
    fn embed(&self, embedding: Tensor) -> GroupStream {
        let deployment = &self.deployment;
        let token_ids = dsl::input_port("token_ids", vec![Extent::BatchRows(RowCountSource::PaddedTokens), Extent::Fixed(Dim::lit(2))], DType::Fp32, false);
        let embedded = op::embedding_with_token_ids("embed_lookup", token_ids, embedding);
        let sublayer_output = if deployment.tensor_parallel_size == 1 {
            dsl::view_with_rows(embedded, SHARD_ROWS, "embedded")
        } else {
            op::row_reduce_scatter("embed_rs", embedded, deployment.rows_per_rank(), SHARD_ROWS, &deployment.row_group)
        };
        // The residual stream starts at zero; layer 0's norm adds the embedding to it.
        let residual = dsl::omitted_writer("empty_residual", &[], sublayer_output.shape(), DType::Bf16,
            "stands for a residual stream nothing has been added to; whether the engine fills one with zeros or runs layer 0's norm without it is not verified");
        GroupStream { residual, sublayer_output }
    }

    /// The hidden states of the layers the draft reads, gathered on every rank of the group: [Tokens, num_aux_layers·hidden].
    fn gather_aux_hidden(&self, stream: GroupStream) -> Tensor {
        let deployment = &self.deployment;
        let gathered = if deployment.tensor_parallel_size == 1 {
            stream.residual
        } else {
            op::repeat("aux_gather", self.num_aux_layers, || {
                op::row_all_gather("row_all_gather", &[stream.residual], deployment.rows_per_rank(), RowCountSource::PaddedTokens, &deployment.row_group)
            })
        };
        let all_layers = deployment.hidden.clone() * self.num_aux_layers;
        op::approximate_view("aux_hidden", gathered, vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(all_layers)], DType::Bf16,
            Approximation::Undefined("stands for the rows of num_aux_layers different layers side by side; the recording gathers one layer that many times"))
    }

    /// Final norm, LM head split by vocabulary, then batch-sharded sampling: an all-to-all turns [L, V/tp] into [L/tp, V], each rank
    /// samples, and the token ids are gathered.
    fn sample(&self, head: &OutputHead, stream: GroupStream) -> Tensor {
        let deployment = &self.deployment;
        let has_tensor_parallel = deployment.tensor_parallel_size > 1;
        let normed = op::residual_rms_norm("final_norm", stream.sublayer_output, stream.residual, head.final_norm);
        let rows = if has_tensor_parallel {
            op::row_all_gather("final_ag", &[normed], deployment.rows_per_rank(), RowCountSource::PaddedTokens, &deployment.row_group)
        } else {
            normed
        };
        dsl::when(&has_rows(LOGITS_ROWS), || {
            let logits = op::gemm("lm_head", dsl::view_with_rows(rows, LOGITS_ROWS, "logits_input"), head.lm_head.transposed(), GemmOutput::New);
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
