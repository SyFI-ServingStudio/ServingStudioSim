//! Shared weights, embedding, residual normalization, DSpark inputs and sampling.
//! Each residual layout supplies its own MoE weights and records its own forward pass.

use std::ops::Range;

use crate::config::{ErgoModelCfg, ErgoParallel, ExpertExchange, TargetAttention};
use common::Fabric;
use kernel::bridge::DType;
use kernel::expert_demand::ExpertDemand;
use kernel::expert_placement::SlotPlacement;
use kernel::Dim;
use language::batch::RowCountSource;
use language::dsl::{self, Approximation, Extent, Tensor};
use model_shared::dspark_draft::DsparkDraft;
use model_shared::logits_exchange::{gather_logits, LogitsExchange};
use op::{self, AllReducePath, CommunicationGroup, ExpertGroup, ExpertParallelGroup, GemmOutput, SandwichNormWeights};

use super::attention::AttentionBlock;
use super::batch::{has_rows, GRAPH_LOGITS_ROWS, LOGITS_ROWS, SAMPLED_REQUESTS, SAMPLED_ROWS};
use super::ffn::DenseMlpBlock;

/// What recording knows of the deployment: group sizes and the ends of the profile grids.
pub struct Deployment {
    pub model: ErgoModelCfg,
    pub tensor_parallel_size: u32,
    pub data_parallel_size: u32,
    /// Rows one decode request runs at a time (k + 1).
    pub rows_per_request: u32,
    pub attention: TargetAttention,
    pub expert_exchange: ExpertExchange,
    pub all_reduce: AllReducePath,
    pub logits_exchange: LogitsExchange,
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
            attention: parallel.attention,
            expert_exchange: parallel.expert_exchange.unwrap_or_default(),
            all_reduce: parallel.all_reduce_path(),
            logits_exchange: parallel.logits_exchange,
            hidden: Dim::param("hidden", model.hidden_size),
            row_group: ExpertParallelGroup {
                rank_count: tensor_parallel_size,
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

/// A projection group's two streams, rows split over its ranks or replicated on every one: the fp32 residual stream, and the next sublayer's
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

pub(super) enum Ffn<Moe> {
    Dense(DenseMlpBlock),
    Moe(Moe),
}

pub(super) struct DecoderLayer<Moe> {
    pub(super) attention: AttentionBlock,
    pub(super) ffn: Ffn<Moe>,
}

pub(super) struct Prologue {
    embedding: Tensor,
    input_norm: Tensor,
}

/// The whole network, or the run of layers one pipeline stage holds.
pub(super) struct Ergo<Moe> {
    pub(super) deployment: Deployment,
    /// The first layer's index in the checkpoint.
    pub(super) first_layer: usize,
    pub(super) layers: Vec<DecoderLayer<Moe>>,
    /// Only in the run that holds layer 0.
    pub(super) prologue: Option<Prologue>,
    /// Only in the run that holds the last layer.
    pub(super) lm_head: Option<Tensor>,
    pub(super) num_aux_layers: u32,
    pub(super) draft: Option<DsparkDraft>,
}

impl<Moe> Ergo<Moe> {
    /// draft: the draft model, and how many target layers' hidden states it reads.
    pub(super) fn new(
        deployment: Deployment,
        demand: &ExpertDemand,
        layer_range: Range<u32>,
        draft: Option<(DsparkDraft, u32)>,
        build_moe: impl Fn(usize, &Deployment, &ExpertGroup) -> Moe,
    ) -> Self {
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
                    Ffn::Moe(build_moe(layer, &deployment, &experts))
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

    pub(super) fn round_aux(&self, stream: GroupStream) -> Tensor {
        op::approximate_dtype(
            "aux_residual",
            stream.residual,
            DType::Bf16,
            Approximation::PriceOnly(
                "the rounding to bf16 is not priced; 7 us, 0.04% of a decode step (B300 capture)",
            ),
        )
    }

    pub(super) fn draft_input(&self, gathered: Tensor) -> Tensor {
        let all_layers = self.deployment.hidden.clone() * self.num_aux_layers;
        op::approximate_view(
            "aux_hidden",
            gathered,
            vec![
                Extent::BatchRows(RowCountSource::Tokens),
                Extent::Fixed(all_layers),
            ],
            DType::Bf16,
            Approximation::Undefined(
                "one residual stands for the rows of num_aux_layers different layers side by side",
            ),
        )
    }

    /// LM head split by vocabulary, then sampling. The final norm is the hidden that the last layer's sandwich norm wrote.
    pub(super) fn sample(&self, lm_head: Tensor, rows: Tensor) -> Tensor {
        match self.deployment.logits_exchange {
            LogitsExchange::TradeForRequests => self.sample_own_requests(lm_head, rows),
            LogitsExchange::GatherOnEveryRank => self.sample_every_row(lm_head, rows),
        }
    }

    /// Every rank gathers all the logits and picks every row's token (SGLang `srt/layers/logits_processor.py`, `_get_logits`). The gather is
    /// in the CUDA graph and takes its padded rows; sampling comes after it, on the real rows.
    fn sample_every_row(&self, lm_head: Tensor, rows: Tensor) -> Tensor {
        dsl::when(&has_rows(LOGITS_ROWS), || {
            let logits = op::gemm("lm_head", dsl::view_with_rows(rows, GRAPH_LOGITS_ROWS, "logits_input"), lm_head.transposed(), GemmOutput::New);
            let logits = op::approximate_dtype("fp32_logits", logits, DType::Fp32,
                Approximation::PriceOnly("--enable-fp32-lm-head writes fp32 logits; the GEMM is priced with bf16 output"));
            let gathered = gather_logits("", logits, self.deployment.group());
            let logits = dsl::view_leading_rows(gathered, LOGITS_ROWS, "real_logits");
            dsl::omitted_launch("grammar_mask", &[logits], "masks every row's logits while a grammar is active; measured 23 µs for 99 rows on B300 with TP8");
            // One int64 token id: two 4-byte columns.
            op::row_reduction("greedy_argmax", logits, Dim::lit(2), DType::Fp32)
        })
    }

    /// Sampling split by batch: an all-to-all turns [L, V/tp] into [L/tp, V], each rank samples, and the token ids are gathered.
    fn sample_own_requests(&self, lm_head: Tensor, rows: Tensor) -> Tensor {
        let deployment = &self.deployment;
        let has_tensor_parallel = deployment.tensor_parallel_size > 1;
        dsl::when(&has_rows(LOGITS_ROWS), || {
            let logits = op::gemm("lm_head", dsl::view_with_rows(rows, LOGITS_ROWS, "logits_input"), lm_head.transposed(), GemmOutput::New);
            let own_logits = op::all_to_all_as_all_reduce("batch_sharded_all_to_all", logits, SAMPLED_ROWS, deployment.group());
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

impl Prologue {
    const EMBEDDING_PRICE: Approximation = Approximation::PriceOnly(
        "the embedding collective and l0_in_norm work on fp32 rows but only bf16 is measured",
    );

    pub(super) fn lookup(&self) -> Tensor {
        let token_ids = dsl::input_port(
            "token_ids",
            vec![
                Extent::BatchRows(RowCountSource::PaddedTokens),
                Extent::Fixed(Dim::lit(2)),
            ],
            DType::Fp32,
            false,
        );
        let embedded = op::embedding_with_token_ids("embed_lookup", token_ids, self.embedding);
        op::approximate_dtype("embedded", embedded, DType::Bf16, Self::EMBEDDING_PRICE)
    }

    pub(super) fn normalize(&self, rows: Tensor) -> GroupStream {
        GroupStream {
            residual: op::approximate_dtype("residual", rows, DType::Fp32, Self::EMBEDDING_PRICE),
            hidden: op::rms_norm("l0_in_norm", rows, self.input_norm, None),
        }
    }
}
