//! GLM-5.2（bf16 或 fp8 checkpoint，H200），每个 GPU 一个 attention DP rank（TP 1），专家跨全部 rank 切，token 经双边 all-to-all 发到专家所在的 rank：
//! `arch/glm52_vllm_dsa_moe.rs` 的 DSL 版本。
//!
//! ```text
//! 每个 DP rank   attention → post norm → dense MLP
//!                          或 → router、选 top-k
//! 整组           建发送索引 → dispatch → 每个 EP rank：按专家排好 → 专家 → 加权加回 token → combine（清零缓冲 → 传输 → 按 token 求和）
//! 每个 DP rank   共享专家（排在后面，不重叠）
//! 可选 MTP 层     只对 decode 请求跑一次，同样的 sparse 层
//! ```
//! 每一段等最慢的 rank 才进下一段，所以各段是单独的 per_rank 区域。

use crate::unison::model::glm52::config::{Glm52ModelCfg, Glm52MtpMode};
use crate::unison::model::glm52::all_to_all_rules::{
    Glm52VllmDsaMoeParallel, NormalizedBatch, destinations_per_token, kv_cache_layout, normalize_input, rows_for_rank, rows_from_tokens,
};
use crate::common::Fabric;
use crate::timing::bridge::DType;
use crate::timing::kernels::moe_alltoall::MoeAlltoallDirection;
use crate::timing::kernels::{
    DsaPersistentTopkDecodeSpec, Fp8BlockQuantSpec, Fp8BlockscaleGroupedGemmSpec, Fp8PerTokenGroupQuantSpec, GroupedGemmSpec, MoeAlltoallPrepareSpec, MoeAlltoallSpec,
    MoeFinalizeRoutingSpec, SingleGemmSpec,
};
use crate::timing::routing::RoutingDistribution;
use crate::timing::{BackendDefaults, BuildError, Dim, PerfApiBridge};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::compile::{CompiledProgram, LayerFolding};
use crate::unison::dsl::{self, Approximation, program, Extent, Tensor};
use crate::unison::model::grouped_experts::{ExpertKernels, Experts};
use crate::unison::model::iterwise::UnisonIterwiseModel;
use crate::unison::op::{self, ExpertAlltoall, ExpertLoad, GemmOutput};

use super::attention::{AttentionKernels, AttentionPath, SelectedTokens, SparseMlaBlock};
use super::batch::{attention_batch, has_rows, rows, ATTENTION};
use super::ffn::SwigluMlp;
use super::mtp::MtpEnds;
use super::tensor_parallel::{common_backends_by_kind, DecoderLayer, Hidden};

/// 每个 EP rank 一份：token_count 是整组的 token，[`ROUTED_ROWS`] 是落到它的 (token, 专家) 行。
const EXPERT_RANKS: &str = "expert_ranks";
const ROUTED_ROWS: RowCountSource = RowCountSource::Named("routed_rows");
/// 最忙的 DP rank 有几行：各 rank 的收发缓冲都按它开。
const BUSIEST_RANK_ROWS: RowCountSource = RowCountSource::Named("busiest_rank_rows");
/// dispatch 时发得最多的 DP rank、收得最多的 EP rank 各多少行；combine 反过来。
const BUSIEST_SENDER_ROWS: RowCountSource = RowCountSource::Named("busiest_sender_rows");
const BUSIEST_RECEIVER_ROWS: RowCountSource = RowCountSource::Named("busiest_receiver_rows");
/// MTP 层的批次：每个 rank 只有 decode 请求，各一行。
const MTP_DECODES: &str = "mtp_decodes";

enum FeedForward {
    Dense(SwigluMlp),
    Moe { router: Tensor, shared_experts: SwigluMlp, experts: Vec<Experts> },
}

struct Layer {
    attention: SparseMlaBlock,
    post_attention_norm: Tensor,
    feed_forward: FeedForward,
}

struct Mtp {
    ends: MtpEnds,
    layer: Layer,
}

struct Glm52AllToAll {
    embedding: Tensor,
    layers: Vec<Layer>,
    final_norm: Tensor,
    lm_head: Tensor,
    mtp: Option<Mtp>,
    exchange: ExpertAlltoall,
    index_top_k: u32,
}

impl Glm52AllToAll {
    /// 每个 DP rank 对自己的行跑一段；没有行的 rank 写零。
    fn each_rank<Output>(&self, mut region: impl FnMut(usize) -> Output) -> Vec<Output> {
        dsl::per_rank_with_local_batch(self.exchange.ep_size, |rank| dsl::when(&has_rows(RowCountSource::Tokens), || region(rank as usize)))
    }

    #[program("forward")]
    fn forward(&self) {
        let embedded = self.each_rank(|_| {
            let token_ids = dsl::input_port("token_ids", vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(Dim::lit(2))], DType::Fp32, false);
            op::embedding_with_token_ids("embedding", token_ids, self.embedding)
        });
        let mut hidden: Vec<Hidden> = embedded.into_iter().map(|embedded| Hidden { sublayer_output: embedded, residual: embedded }).collect();
        let mut selected = vec![None; hidden.len()];
        for (index, layer) in self.layers.iter().enumerate() {
            hidden = dsl::in_layer(index, || self.layer(layer, &hidden, &mut selected));
        }
        let normed = self.each_rank(|rank| op::residual_rms_norm("final_norm", hidden[rank].sublayer_output, hidden[rank].residual, self.final_norm));
        let logits = self.each_rank(|rank| {
            let sampled = dsl::view_with_rows(normed[rank], RowCountSource::Requests, "sampled_rows");
            op::gemm("lm_head", sampled, self.lm_head.transposed(), GemmOutput::New)
        });
        dsl::output_port("logits", logits);
        if let Some(mtp) = &self.mtp {
            dsl::in_layer(self.layers.len(), || dsl::on_batch(MTP_DECODES, || self.draft(mtp, &normed)));
        }
    }

    fn draft(&self, mtp: &Mtp, previous_hidden: &[Tensor]) {
        let combined = self.each_rank(|rank| {
            // decode 请求的行，排在 prefill 行之前。
            mtp.ends.combine_inputs(dsl::view_leading_rows(previous_hidden[rank], RowCountSource::Tokens, "mtp.previous_hidden"))
        });
        let hidden: Vec<Hidden> = combined.into_iter().map(|combined| Hidden { sublayer_output: combined, residual: combined }).collect();
        // IndexShare：用这个请求第一次 MTP 前向选好的下标，那次前向不在这一迭代里。
        let mut selected = dsl::per_rank_with_local_batch(self.exchange.ep_size, |_| (!mtp.layer.attention.computes_index()).then(|| SelectedTokens {
            indices: dsl::input_port("mtp.selected_tokens", vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(Dim::param("index_topk", self.index_top_k))], DType::Fp32, false),
            indexer_query: None,
        }));
        let hidden = self.layer(&mtp.layer, &hidden, &mut selected);
        dsl::output_port("draft_logits", self.each_rank(|rank| mtp.ends.logits(hidden[rank])));
    }

    fn layer(&self, layer: &Layer, hidden: &[Hidden], selected: &mut [Option<SelectedTokens>]) -> Vec<Hidden> {
        // attention 块自己处理没有行的 rank。
        let residuals = dsl::per_rank_with_local_batch(self.exchange.ep_size, |rank| {
            let Hidden { sublayer_output, residual } = hidden[rank as usize];
            dsl::on_batch(ATTENTION, || layer.attention.forward(sublayer_output, residual, &mut selected[rank as usize]))
        });
        let normalize = |rank: usize| op::residual_rms_norm("post_attention_norm", residuals[rank], hidden[rank].residual, layer.post_attention_norm);
        let outputs = match &layer.feed_forward {
            FeedForward::Dense(mlp) => self.each_rank(|rank| mlp.forward(normalize(rank))),
            FeedForward::Moe { router, shared_experts, experts } => {
                let routed = self.each_rank(|rank| {
                    let normed = normalize(rank);
                    (normed, self.select_experts(normed, *router))
                });
                let (normed, topk_ids): (Vec<Tensor>, Vec<Tensor>) = routed.into_iter().unzip();
                let combined = dsl::one_rank_for_all("moe.busiest_rank",
                    dsl::when(&has_rows(BUSIEST_RANK_ROWS), || self.exchange_and_run(experts, &normed, &topk_ids)),
                    Approximation::PriceOnly("every rank sends and combines its own rows; the exchange and the combine are priced once, on the busiest rank's"));
                // 共享专家排在 routed 后面。
                self.each_rank(|rank| {
                    let shared = shared_experts.forward(normed[rank]);
                    dsl::omitted_launch("moe.add_shared", &[combined, shared], super::ffn::SHARED_EXPERTS_NOT_ADDED);
                    dsl::view_with_rows(combined, RowCountSource::Tokens, "moe.output_rows")
                })
            }
        };
        outputs.into_iter().zip(residuals).map(|(sublayer_output, residual)| Hidden { sublayer_output, residual }).collect()
    }

    /// 路由打分并选 top-k 个专家。返回 (权重, 下标)。
    fn select_experts(&self, normed: Tensor, router: Tensor) -> Tensor {
        let cast = op::elementwise("moe.router.fp32_cast", &[normed], vec![normed.last_dim()], DType::Fp32);
        let logits = op::gemm("moe.router.gemm", op::approximate_dtype("moe.router.gemm_input", cast, router.dtype(),
            Approximation::PriceOnly("the router scores in fp32; it is priced as a gemm of the same shape in the checkpoint dtype")), router.transposed(), GemmOutput::New);
        // 读打分和 sigmoid 之后的分数各一遍，写每个选中的专家一个 fp32 权重和一个 int32 下标。
        let read_bytes = 2 * router.shape()[0].fixed().clone() * DType::Fp32.size_bytes();
        let selected = 2 * Dim::param("top_k", self.exchange.experts_per_token);
        op::elementwise_with_bytes("moe.router.select", &[logits], RowCountSource::Tokens, read_bytes, selected.clone() * DType::Fp32.size_bytes(), selected, DType::Fp32)
    }

    /// dispatch → 专家 → combine。返回加回 token 的 routed 输出 [最忙 rank 的行, hidden]。
    fn exchange_and_run(&self, experts: &[Experts], normed: &[Tensor], topk_ids: &[Tensor]) -> Tensor {
        let send_indices = op::moe_alltoall_prepare("moe.dispatch_prepare", topk_ids, BUSIEST_RANK_ROWS, &self.exchange);
        let received = op::moe_alltoall_with_rows("moe.dispatch", normed, send_indices, MoeAlltoallDirection::Dispatch, BUSIEST_SENDER_ROWS, BUSIEST_RECEIVER_ROWS, &self.exchange);
        let hidden = received.last_dim();
        let partial = dsl::on_batch(EXPERT_RANKS, || {
            let each_expert_rank = |region: &mut dyn FnMut(usize) -> Tensor| dsl::per_rank_with_local_batch(self.exchange.ep_size, |rank| region(rank as usize));
            let received = dsl::view_with_rows(received, ROUTED_ROWS, "moe.received_rows");
            let expanded = each_expert_rank(&mut |_| dsl::when(&has_rows(ROUTED_ROWS), || op::elementwise("moe.expand_input_rows", &[received], vec![hidden.clone()], DType::Bf16)));
            let outputs = each_expert_rank(&mut |rank| experts[rank].forward("moe.routed_experts", expanded[rank]));
            each_expert_rank(&mut |rank| experts[rank].finalize("moe.finalization", outputs[rank]))
        });
        // 传输之前把 [行, top_k, hidden] 的缓冲清零，传输写进去，再沿 top_k 求和。
        let row_bytes = hidden.clone() * DType::Bf16.size_bytes();
        let staged_width = hidden.clone() * Dim::param("top_k", self.exchange.experts_per_token);
        let staged_bytes = staged_width.clone() * DType::Bf16.size_bytes();
        let staged = op::elementwise_with_bytes("moe.combine.output_fill", &[], BUSIEST_RANK_ROWS, Dim::lit(0), staged_bytes.clone(), staged_width, DType::Bf16);
        let returned = op::moe_alltoall_with_rows("moe.combine.transfer", &partial, send_indices, MoeAlltoallDirection::Combine, BUSIEST_RECEIVER_ROWS, BUSIEST_SENDER_ROWS, &self.exchange);
        op::elementwise_with_bytes("moe.combine.reduce", &[staged, returned], BUSIEST_RANK_ROWS, staged_bytes, row_bytes, hidden, DType::Bf16)
    }
}

fn backend_defaults(fp8: bool) -> BackendDefaults {
    let backends = common_backends_by_kind(&["vllm_flashmla_bf16"])
        .kind::<DsaPersistentTopkDecodeSpec>(&["vllm_cuda"])
        .kind::<MoeAlltoallPrepareSpec>(&["flashinfer_mnnvl"])
        .kind::<MoeAlltoallSpec>(&["flashinfer_mnnvl"])
        .kind::<MoeFinalizeRoutingSpec>(&["flashinfer_trtllm"]);
    if fp8 {
        backends.kind_with_dtype::<SingleGemmSpec>(DType::Fp8E4m3, &["deepgemm"])
            .kind::<Fp8PerTokenGroupQuantSpec>(&["vllm_cuda"])
            .kind::<Fp8BlockQuantSpec>(&["flashinfer_trtllm"])
            .kind::<Fp8BlockscaleGroupedGemmSpec>(&["flashinfer_trtllm"])
    } else {
        backends.kind::<GroupedGemmSpec>(&["torch"])
    }
}

/// 各 EP rank 的专家：全部专家按编号连续切，每个专家的比例取自路由分布。
struct ExpertShards {
    rank_ppm: Vec<Vec<u32>>,
    experts_per_token: u32,
    destinations_per_token: f64,
}

impl ExpertShards {
    fn load(&self, rank: usize) -> ExpertLoad {
        ExpertLoad { local_ppm: self.rank_ppm[rank].clone(), experts_per_token: self.experts_per_token, token_rows: RowCountSource::Tokens, routed_rows: ROUTED_ROWS }
    }

    fn iteration_batch(&self, batch: &NormalizedBatch) -> IterationBatch {
        let iteration = IterationBatch::from_rank_batches(batch.groups.iter().map(|group| {
            rows(group.batch_tokens, group.request_count).with_named_batch(ATTENTION, attention_batch(&group.attention_input, group.request_count, 1))
        }).collect());
        let routed_rows: Vec<u32> = self.rank_ppm.iter().map(|local_ppm| rows_for_rank(batch.routed_selections, local_ppm)).collect();
        let expert_ranks = routed_rows.iter().map(|&routed| rows(iteration.token_count, 0).with_row_count("routed_rows", routed)).collect();
        let busiest = |values: &mut dyn Iterator<Item = u32>| values.max().unwrap_or(0);
        // 一个 token 选中同一个 rank 上的几个专家只过一次线，收发两边都按这个比例折算。
        let received_per_selection = self.destinations_per_token / f64::from(self.experts_per_token);
        iteration
            .with_row_count("busiest_rank_rows", busiest(&mut batch.groups.iter().map(|group| group.batch_tokens)))
            .with_row_count("busiest_sender_rows", busiest(&mut batch.groups.iter().map(|group| rows_from_tokens(group.batch_tokens, self.destinations_per_token))))
            .with_row_count("busiest_receiver_rows", busiest(&mut routed_rows.iter().map(|&routed| rows_from_tokens(routed, received_per_selection))))
            .with_named_batch(EXPERT_RANKS, IterationBatch::from_rank_batches(expert_ranks))
    }
}

/// fp8：checkpoint 的线性层和专家是 fp8（lm_head 和 embedding 仍是 bf16）。mtp_mode 不是 Off 时每个 decode 请求再跑一次 MTP 层。
pub fn build(name: String, model: &Glm52ModelCfg, parallel: &Glm52VllmDsaMoeParallel, routing: &RoutingDistribution, fp8: bool, mtp_mode: Glm52MtpMode, folding: LayerFolding,
    bridge: &PerfApiBridge) -> Result<UnisonIterwiseModel, BuildError> {
    let (ep_size, num_experts) = (u32::from(parallel.ep_size), model.num_experts.get());
    let nodes_fill = parallel.nvl_num_gpu > 0 && parallel.nvl_num_gpu <= parallel.ep_size && parallel.ep_size % parallel.nvl_num_gpu == 0;
    if ep_size == 0 || num_experts % ep_size != 0 || !nodes_fill || routing.num_experts() != num_experts {
        return Err(BuildError::InvalidProgram { program: name, reason: format!("{num_experts} 个专家不能按 ep_size {ep_size}、每节点 {} 个 GPU 切，或路由分布的专家数 {} 不对",
            parallel.nvl_num_gpu, routing.num_experts()) });
    }
    let shards = ExpertShards {
        rank_ppm: routing.ppm().chunks((num_experts / ep_size) as usize).map(<[u32]>::to_vec).collect(),
        experts_per_token: model.router_top_k,
        destinations_per_token: destinations_per_token(ep_size, model.router_top_k, num_experts),
    };
    let linear_dtype = if fp8 { DType::Fp8E4m3 } else { DType::Bf16 };
    let path = AttentionPath {
        tensor_parallel_size: 1,
        max_model_len: model.max_context.get(),
        verify_width: 1,
        linear_dtype,
        decode_topk_measured: false,
        kernels: AttentionKernels::FlashMlaBf16,
        // 32 头的打分没有测过，原 arch 用 64 头的行。
        scoring_heads: Some(64),
        prefill_rows_follow_decode: true,
    };
    let sparse_layer = |layer: usize, computes_index: bool| Layer {
        attention: SparseMlaBlock::new(layer, model, computes_index, &path),
        post_attention_norm: DecoderLayer::norm_weight(layer, model),
        feed_forward: FeedForward::Moe {
            router: dsl::parameter(&format!("layers.{layer}.moe.router.weight"), vec![model.num_experts.clone(), model.hidden_dim.clone()], linear_dtype),
            shared_experts: SwigluMlp::new(layer, "moe.shared_experts", &model.hidden_dim, model.moe_intermediate_dim.clone() * model.num_shared_experts, linear_dtype),
            experts: (0..ep_size as usize).map(|rank| Experts::new(&format!("layers.{layer}.moe.routed_rank{rank}"), &model.hidden_dim, &model.moe_intermediate_dim, linear_dtype,
                shards.load(rank), if fp8 { ExpertKernels::BlockScaleFp8 } else { ExpertKernels::GroupedGemm })).collect(),
        },
    };
    let recording = dsl::record(&parallel.gpu_name, || {
        dsl::provide_row_counts(super::batch::PROVIDED_ROW_COUNTS);
        dsl::provide_row_counts(&[ROUTED_ROWS, BUSIEST_RANK_ROWS, BUSIEST_SENDER_ROWS, BUSIEST_RECEIVER_ROWS]);
        let vocab_by_hidden = || vec![model.vocab_size.clone(), model.hidden_dim.clone()];
        let layers = (0..model.num_layers as usize).map(|layer| {
            let computes_index = model.full_index_layers.contains(&(layer as u32));
            if model.mlp_layer_types[layer] != "dense" {
                return sparse_layer(layer, computes_index);
            }
            Layer {
                attention: SparseMlaBlock::new(layer, model, computes_index, &path),
                post_attention_norm: DecoderLayer::norm_weight(layer, model),
                feed_forward: FeedForward::Dense(SwigluMlp::new(layer, "dense_ffn", &model.hidden_dim, model.dense_intermediate_dim.clone(), linear_dtype)),
            }
        }).collect();
        let lm_head = dsl::parameter("lm_head.weight", vocab_by_hidden(), DType::Bf16);
        let mtp_layer = model.num_layers as usize;
        Glm52AllToAll {
            embedding: dsl::parameter("embedding.weight", vocab_by_hidden(), DType::Bf16),
            layers,
            final_norm: dsl::parameter("final_norm.weight", vec![model.hidden_dim.clone()], DType::Bf16),
            lm_head,
            mtp: (mtp_mode != Glm52MtpMode::Off).then(|| Mtp {
                // 原 arch 的 MTP 采样头跟着线性层的精度走，主体的不跟；fp8 时当成另一份权重。
                ends: MtpEnds::new(mtp_layer, model, linear_dtype, if fp8 { dsl::parameter("mtp.lm_head.weight", vocab_by_hidden(), linear_dtype) } else { lm_head }),
                layer: sparse_layer(mtp_layer, mtp_mode == Glm52MtpMode::FullIndex),
            }),
            exchange: ExpertAlltoall { ep_size, experts_per_token: model.router_top_k, num_experts, fabric: Fabric::Nvlink },
            index_top_k: model.index_top_k,
        }.forward();
    });
    let forward = CompiledProgram::build(&recording, "forward", &name, folding, &backend_defaults(fp8), bridge)?;
    let (rank_count, drafts) = (parallel.ep_size, mtp_mode != Glm52MtpMode::Off);
    Ok(UnisonIterwiseModel {
        name,
        forward,
        batch_rule: Box::new(move |input| {
            let normalized = normalize_input(input, rank_count)?;
            let batch = shards.iteration_batch(&normalized);
            Ok(if drafts { batch.with_named_batch(MTP_DECODES, shards.iteration_batch(&normalized.decode_only())) } else { batch })
        }),
        kv_cache_layout: kv_cache_layout(mtp_mode),
        weight_layout: None,
        gpus_per_replica: rank_count,
        attention_dp_groups: rank_count,
        logs_decode_kv_lens: false,
    })
}
