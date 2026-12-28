//! 层结构、forward、部署的 backend 设定，以及接到 `SpeculativeUnifiedModel`。

use crate::arch::contract::{SpeculativeArchInput, SpeculativeUnifiedModel};
use crate::arch::kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark::{kv_cache_layout, KimiDsparkCfg, KimiK31ModelCfg, KimiK31Parallel};
use crate::arch::kv_layout::KvCacheLayout;
use crate::common::Fabric;
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::kernels::{
    AllReduceFusionSpec, AllReduceSpec, DsaIndexCacheAppendSpec, DsaMqaLogitsPrefillSpec, DsaPagedMqaLogitsDecodeSpec, DsaSparseMlaAttentionSpec,
    DsaSparseMlaPrefillSpec, DsaTopkPrefillSpec, ElementwiseSpec, FlashinferAttnRectSpec, GdnCausalConvDecodeSpec, GdnCausalConvPrefillSpec,
    GemmFp32OutputSpec, KdaChunkPrefillSpec, KdaRecoverSSMVerifySpec, MlaCacheAppendSpec, MoeEpQuantizedAllGatherSpec, MoeEpReduceScatterSpec,
    Nvfp4FusedMoeSpec, Nvfp4QuantSpec, RmsNormSpec, RowAllGatherSpec, SigmoidGatedRmsNormSpec, SiluAndMulSpec, SingleGemmSpec, SparseMlaShardQSpec,
    StaticFp8QuantSpec,
};
use crate::timing::{BackendDefaults, BuildError, CostManifest, Dim, LeafMetrics, PerfApiBridge, SlotInput};
use crate::unison::batch::RowCountSource;
use crate::unison::compile::{CompiledProgram, LayerFolding};
use crate::unison::config_constants::ConfigConstants;
use crate::unison::dsl::{self, program, Extent, Tensor};
use crate::unison::op::{self, CommunicationGroup, ExpertParallelGroup, ExpertRouting, GemmOutput, RowsPerRank};

use super::batch::{has_rows, BatchRules, ATTENTION_GROUPS, DRAFT, LOGITS_ROWS, TENSOR_PARALLEL_RANKS};
use super::draft::DsparkDraft;
use super::kda::KdaAttentionBlock;
use super::mla::MlaAttentionBlock;
use super::moe::{GatedMlp, LatentMoeBlock, MoeExchange};

/// 每个 kernel 的默认候选 backend（值取自原 arch 的 `KimiK31Backends` 和它写死的常量）。
fn backend_defaults(parallel: &KimiK31Parallel) -> BackendDefaults {
    let backends = &parallel.backends;
    let defaults = BackendDefaults::new()
        .kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &backends.bf16_gemm)
        .kind_with_dtype::<SingleGemmSpec>(DType::Mxfp8E4m3, &backends.mxfp8_gemm)
        // vLLM `GateLinear`：16 个 token 以内 ll_bf16，以上 cuBLAS。
        .kind::<GemmFp32OutputSpec>(&["vllm_gate_linear"])
        .kind::<ElementwiseSpec>(&backends.elementwise)
        .kind::<RmsNormSpec>(&backends.rms_norm)
        .kind::<SiluAndMulSpec>(&backends.act)
        .kind::<GdnCausalConvDecodeSpec>(&backends.conv_decode)
        .kind::<GdnCausalConvPrefillSpec>(&backends.conv_prefill)
        .kind::<KdaRecoverSSMVerifySpec>(&backends.kda_verify)
        .kind::<KdaChunkPrefillSpec>(&backends.kda_prefill)
        .kind::<SigmoidGatedRmsNormSpec>(&backends.gated_norm)
        .call("mla.q_absorb", &backends.q_absorb)
        .call("mla.v_up", &backends.v_up)
        .kind::<DsaIndexCacheAppendSpec>(&backends.index_cache_append)
        .kind::<DsaPagedMqaLogitsDecodeSpec>(&backends.index_decode_logits)
        .call("mla.index_decode_topk", &backends.index_decode_topk)
        .call("mla.index_decode_topk_persistent", &backends.index_decode_topk_persistent)
        .call("mla.index_decode_topk_graph", &backends.index_decode_topk_graph)
        .kind::<DsaMqaLogitsPrefillSpec>(&backends.index_prefill_logits)
        .kind::<DsaTopkPrefillSpec>(&backends.index_prefill_topk)
        .kind::<MlaCacheAppendSpec>(&backends.mla_cache_append)
        .kind::<StaticFp8QuantSpec>(&backends.static_quant)
        .kind::<DsaSparseMlaAttentionSpec>(&backends.sparse_attention)
        .kind::<DsaSparseMlaPrefillSpec>(&backends.sparse_prefill)
        .kind::<SparseMlaShardQSpec>(&backends.shard_q)
        .kind::<Nvfp4QuantSpec>(&["vllm_cuda"])
        .kind::<AllReduceFusionSpec>(&["flashinfer_mnnvl"])
        .kind::<AllReduceSpec>(&["nccl"])
        .kind::<FlashinferAttnRectSpec>(&["vllm_fa4_split32"]);
    if is_sequence_parallel(parallel) {
        defaults
            .kind::<Nvfp4FusedMoeSpec>(&["flashinfer_trtllm_routed_sm100"])
            .kind::<RowAllGatherSpec>(&["vllm_pynccl"])
            .kind::<MoeEpQuantizedAllGatherSpec>(&["vllm_pynccl"])
            .kind::<MoeEpReduceScatterSpec>(&["vllm_pynccl"])
            // TP 组内的 reduce-scatter 走 MNNVL，和 EP 的不同。
            .call("embedding.sp_reduce_scatter", &["mnnvl_lamport"])
            .call("attention.sp_reduce_scatter", &["mnnvl_lamport"])
    } else {
        defaults.kind::<Nvfp4FusedMoeSpec>(&["flashinfer_trtllm_sm100"])
    }
}

/// 多个 DP 组时用序列并行。
fn is_sequence_parallel(parallel: &KimiK31Parallel) -> bool {
    parallel.dp_size > 1
}

// ───────────────────────── 通信边界 ─────────────────────────

/// TP 组的 all-reduce。
#[derive(Clone, Copy)]
pub struct TensorParallelGroup {
    pub group: CommunicationGroup,
    /// 一次迭代最多的行数（最大捕获尺寸，至少 4096）：放得进 fused workspace 时不铸 NCCL 的 slot。
    pub max_rows: u32,
}

impl TensorParallelGroup {
    pub fn all_reduce(&self, name: &str, value: Tensor) -> Tensor {
        op::fusion_or_nccl_all_reduce_up_to(name, value, self.group, self.max_rows)
    }
}

/// 子层怎么接到 attention 的行上。
enum AttentionBoundary {
    /// 纯 TP：每个 GPU 已经有全部行，attention 输出 all-reduce。
    TensorParallel(TensorParallelGroup),
    /// 序列并行：进 attention 前在 TP 组内收齐行，出来时求和并切回自己的行。
    SequenceParallel(ExpertParallelGroup),
}

impl AttentionBoundary {
    /// TP 组内求和并按行切回：partial 是 [PaddedTokens(整组), hidden]，返回这个 GPU 的行。
    fn scatter_rows(name: &str, partial_outputs: &[Tensor], group: &ExpertParallelGroup) -> Tensor {
        let gathered: Vec<Tensor> = partial_outputs.iter()
            .map(|&partial| dsl::view_with_rows(partial, RowCountSource::GatheredTokens, &format!("{name}.partial")))
            .collect();
        dsl::on_batch(TENSOR_PARALLEL_RANKS, || op::moe_ep_reduce_scatter(name, &gathered, RowCountSource::PaddedTokens, group)[0])
    }
}

// ───────────────────────── 层 ─────────────────────────

enum Attention {
    Kda(KdaAttentionBlock),
    Mla(MlaAttentionBlock),
}

impl Attention {
    fn forward(&self, input: Tensor) -> Tensor {
        match self {
            Attention::Kda(attention) => attention.forward(input),
            Attention::Mla(attention) => attention.forward(input),
        }
    }
}

enum Ffn {
    Dense(GatedMlp),
    Moe(LatentMoeBlock),
}

struct DecoderLayerBlock {
    attention: Attention,
    ffn: Ffn,
}

// ───────────────────────── 模型 ─────────────────────────

struct KimiK31 {
    dp_size: u32,
    embedding: Tensor,
    layers: Vec<DecoderLayerBlock>,
    final_norm: Tensor,
    lm_head: Tensor,
    rms_norm_eps: Option<f64>,
    hidden: Dim,
    boundary: AttentionBoundary,
    draft: DsparkDraft,
}

impl KimiK31 {
    fn new(model: &KimiK31ModelCfg, draft: &KimiDsparkCfg, parallel: &KimiK31Parallel, rules: &BatchRules, demand: &ExpertDemand, constants: &ConfigConstants) -> Self {
        let sequence_parallel = is_sequence_parallel(parallel);
        let (tp_size, dp_size) = (rules.tp_size, rules.dp_size);
        let expert_rank_count = tp_size * dp_size;
        let tensor_parallel_size = Dim::param("tp", tp_size);
        let hidden = Dim::param("hidden", model.hidden);
        let max_rows = rules.capture_sizes.last().copied().unwrap_or(4096).max(4096);
        let all_reduce = TensorParallelGroup { group: CommunicationGroup { rank_count: tp_size, fabric: Fabric::Nvlink }, max_rows };
        let routing = ExpertRouting {
            num_experts: Dim::param("num_experts", model.num_experts),
            top_k: model.experts_per_token,
            n_group: 1,
            topk_group: 1,
            scaling_numerator: 1,
            scaling_denominator: 1,
            method: "deepseek_v3".to_string(),
            demand: demand.clone(),
            gated_activation: model.routed_gated_activation.clone(),
            // 图重放把 routed 的行补齐到捕获尺寸，这些点直接测。
            extra_token_points: rules.capture_sizes.clone(),
            rule: constants.routing.clone(),
            swiglu_limit: constants.swiglu_limit,
        };
        let shared_intermediate = Dim::param("moe_intermediate", model.moe_intermediate_size) * model.num_shared_experts;
        // 序列并行时共享专家每个 GPU 一份完整的，否则按 TP 切。
        let shared_intermediate = if sequence_parallel { shared_intermediate } else { shared_intermediate / tensor_parallel_size.clone() };
        let exchange = || {
            if !sequence_parallel {
                return MoeExchange::TensorParallel(all_reduce);
            }
            MoeExchange::ExpertParallel(ExpertParallelGroup {
                rank_count: expert_rank_count,
                fabric: parallel.ep_fabric,
                max_total_tokens: max_rows * dp_size,
                // 捕获尺寸 c 的图重放：每个 DP 组 c 行，EP 组合计 c·dp 行。
                extra_total_tokens: rules.capture_sizes.iter().map(|&size| size * dp_size).collect(),
                max_rank_tokens_per_launch: None,
            })
        };
        let layers = (0..model.num_layers).map(|layer| {
            let index = layer as usize;
            let attention = if model.mla_layers.contains(&layer) {
                Attention::Mla(MlaAttentionBlock::new(index, model, &tensor_parallel_size, parallel.max_model_len, rules.verify_width(), constants.rms_norm_eps))
            } else {
                Attention::Kda(KdaAttentionBlock::new(index, model, &tensor_parallel_size, rules.verify_width(), constants))
            };
            let ffn = if layer < model.first_k_dense_replace {
                Ffn::Dense(GatedMlp::new(index, "dense_ffn", &hidden, Dim::param("intermediate", model.intermediate_size) / tensor_parallel_size.clone(), DType::Bf16))
            } else {
                Ffn::Moe(LatentMoeBlock::new(index, model, routing.clone(), expert_rank_count, shared_intermediate.clone(), exchange(), constants.rms_norm_eps))
            };
            DecoderLayerBlock { attention, ffn }
        }).collect();
        let vocab_per_rank = Dim::param("vocab", model.vocab_size) / tensor_parallel_size.clone();
        KimiK31 {
            dp_size,
            embedding: dsl::parameter("embedding.weight", vec![vocab_per_rank.clone(), hidden.clone()], DType::Bf16),
            layers,
            final_norm: dsl::parameter("final_norm.weight", vec![hidden.clone()], DType::Bf16),
            lm_head: dsl::parameter("lm_head.weight", vec![vocab_per_rank, hidden.clone()], DType::Bf16),
            rms_norm_eps: constants.rms_norm_eps,
            hidden,
            boundary: if sequence_parallel {
                AttentionBoundary::SequenceParallel(ExpertParallelGroup { rank_count: tp_size, fabric: Fabric::Nvlink, max_total_tokens: max_rows, extra_total_tokens: Vec::new(), max_rank_tokens_per_launch: None })
            } else {
                AttentionBoundary::TensorParallel(all_reduce)
            },
            draft: DsparkDraft::new(draft, parallel.draft_tokens, &tensor_parallel_size, all_reduce),
        }
    }

    #[program("forward")]
    fn forward(&self) {
        // Sim 的 DType 没有整数 32 位；token id 不计价，借 Fp32 表示每个 4 字节。
        let token_ids = dsl::input_port("token_ids", vec![Extent::BatchRows(RowCountSource::PaddedTokens)], DType::Fp32, false);
        let embedded = op::embedding("embedding", token_ids, self.embedding);
        let mut output = match &self.boundary {
            AttentionBoundary::TensorParallel(group) => group.all_reduce("embedding_all_reduce", embedded),
            AttentionBoundary::SequenceParallel(group) => AttentionBoundary::scatter_rows("embedding.sp_reduce_scatter", &[embedded], group),
        };
        let mut accumulator = output;
        for (index, layer) in self.layers.iter().enumerate() {
            dsl::in_layer(index, || {
                let input = self.attention_residual("attn_res", output, &mut accumulator);
                output = self.attention(&layer.attention, input);
                let input = self.attention_residual("ffn_res", output, &mut accumulator);
                output = match (&layer.ffn, &self.boundary) {
                    (Ffn::Dense(mlp), AttentionBoundary::TensorParallel(group)) => group.all_reduce("ffn_all_reduce", mlp.forward(input)),
                    (Ffn::Dense(mlp), AttentionBoundary::SequenceParallel(_)) => {
                        let output = mlp.forward(input);
                        dsl::omitted_launch("ffn_exchange", &[output], "no communication after the dense FFN is recorded under sequence parallelism; what the engine does here is not known");
                        output
                    }
                    (Ffn::Moe(moe), _) => moe.forward(input),
                };
            });
        }
        let combined = self.attention_residual("final_attn_res", output, &mut accumulator);
        let normed = op::rms_norm("final_norm", combined, self.final_norm, self.rms_norm_eps);
        // 要采样的行在各组之间不同：verify 行加每个 prefill 块的最后一行。
        let logits = dsl::on_batch(ATTENTION_GROUPS, || dsl::per_rank_with_local_batch(self.dp_size, |_| {
            let sampled_rows = dsl::view_with_rows(normed, LOGITS_ROWS, "sampled_rows");
            dsl::when(&has_rows(LOGITS_ROWS), || op::gemm("lm_head", sampled_rows, self.lm_head.transposed(), GemmOutput::New))
        }));
        dsl::output_port("logits", logits);
        let drafted = dsl::on_batch(DRAFT, || dsl::per_rank_with_local_batch(self.dp_size, |dp_group| self.draft.forward(dp_group)));
        dsl::output_port("draft_token_ids", drafted);
    }

    /// 块 attention residual（`attn_res_fwd_online_v2`）：读上一个子层的输出和块累加器，写合并后的行和新的累加器。
    fn attention_residual(&self, name: &str, previous_output: Tensor, accumulator: &mut Tensor) -> Tensor {
        let written = op::elementwise(name, &[previous_output, *accumulator], vec![2 * self.hidden.clone()], DType::Bf16);
        dsl::define_parts(written, &[("combined", self.hidden.clone()), ("accumulator", self.hidden.clone())]);
        *accumulator = dsl::part(written, "accumulator");
        dsl::part(written, "combined")
    }

    /// input 和返回值都是这个 GPU 的行；attention 在各 DP 组自己的批次上跑，墙钟取最慢的组。
    fn attention(&self, attention: &Attention, input: Tensor) -> Tensor {
        let on_every_group = |input: Tensor| {
            dsl::on_batch(ATTENTION_GROUPS, || dsl::per_rank_with_local_batch(self.dp_size, |_| attention.forward(input)))
        };
        match &self.boundary {
            AttentionBoundary::TensorParallel(group) => group.all_reduce("attn_all_reduce", dsl::own_rank("attention.groups", on_every_group(input))),
            AttentionBoundary::SequenceParallel(group) => {
                let rows_per_rank = RowsPerRank::RankBatches(RowCountSource::PaddedTokens);
                let group_input = dsl::on_batch(TENSOR_PARALLEL_RANKS, || {
                    op::row_all_gather("attention.sp_all_gather", &[input], rows_per_rank, RowCountSource::PaddedTokens, group)
                });
                AttentionBoundary::scatter_rows("attention.sp_reduce_scatter", &on_every_group(group_input), group)
            }
        }
    }
}

// ───────────────────────── 接到 Sim ─────────────────────────

pub struct UnisonKimiK31Model {
    pub name: String,
    rules: BatchRules,
    kv_cache_layout: KvCacheLayout,
    forward: CompiledProgram,
}

/// 检查模型能不能按这个部署切分（同原 arch 的 `build`）。
fn check_partition(model: &KimiK31ModelCfg, draft: &KimiDsparkCfg, parallel: &KimiK31Parallel) -> Result<(), String> {
    let (tp_size, dp_size) = (u32::from(parallel.tp_size), u32::from(parallel.dp_size));
    if tp_size < 2 || dp_size < 1 {
        return Err("the TP-attention graph needs tp_size >= 2 and dp_size >= 1".into());
    }
    let shared_intermediate = model.moe_intermediate_size * model.num_shared_experts;
    let divisions = [
        ("KDA heads", model.kda_num_heads, tp_size),
        ("MLA heads", model.num_attention_heads, tp_size),
        ("intermediate_size", model.intermediate_size, tp_size),
        ("shared intermediate", shared_intermediate, if is_sequence_parallel(parallel) { 1 } else { tp_size }),
        ("experts", model.num_experts, tp_size * dp_size),
        ("vocab", model.vocab_size, tp_size),
        ("draft heads", draft.num_heads, tp_size),
        ("draft kv heads", draft.num_kv_heads, tp_size),
        ("draft intermediate", draft.intermediate_size, tp_size),
        ("draft vocab", draft.vocab_size, tp_size),
    ];
    match divisions.iter().find(|(_, value, parts)| value % parts != 0) {
        Some((what, value, parts)) => Err(format!("{what} {value} must divide by {parts}")),
        None => Ok(()),
    }
}

pub fn build(model_name: String, model: &KimiK31ModelCfg, draft: &KimiDsparkCfg, parallel: &KimiK31Parallel, demand: &ExpertDemand, constants: &ConfigConstants, folding: LayerFolding,
    bridge: &PerfApiBridge) -> Result<UnisonKimiK31Model, BuildError> {
    check_partition(model, draft, parallel).map_err(|reason| BuildError::InvalidProgram { program: model_name.clone(), reason })?;
    let rules = BatchRules::new(model, draft, parallel);
    let recording = dsl::record(&parallel.gpu_name, || {
        dsl::provide_row_counts(super::batch::PROVIDED_ROW_COUNTS);
        dsl::provide_row_counts(crate::unison::model::query_shard::PROVIDED_ROW_COUNTS);
        KimiK31::new(model, draft, parallel, &rules, demand, constants).forward();
    });
    let forward = CompiledProgram::build(&recording, "forward", &model_name, folding, &backend_defaults(parallel), bridge)?;
    Ok(UnisonKimiK31Model { name: model_name, rules, kv_cache_layout: kv_cache_layout(model, draft, parallel), forward })
}

impl UnisonKimiK31Model {
    pub fn forward_program(&self) -> &CompiledProgram {
        &self.forward
    }

    fn valid_batch(&self, input: &SpeculativeArchInput) -> crate::unison::batch::IterationBatch {
        self.rules.iteration_batch(input).unwrap_or_else(|reason| panic!("invalid Kimi-K3.1 input: {reason}"))
    }

    #[cfg(test)]
    pub(super) fn batch_rules(&self) -> &BatchRules {
        &self.rules
    }
}

impl SpeculativeUnifiedModel for UnisonKimiK31Model {
    fn check_input(&self, batch: &SpeculativeArchInput) -> Result<(), String> {
        self.rules.iteration_batch(batch).map(|_| ())
    }

    fn eval_speculative_iter(&self, batch: &SpeculativeArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        self.forward.eval(&self.valid_batch(batch), slots, scratch)
    }

    fn eval_speculative_iter_with_inputs(&self, batch: &SpeculativeArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>) -> LeafMetrics {
        inputs.clear();
        self.forward.eval_with_inputs(&self.valid_batch(batch), slots, scratch, inputs)
    }

    fn cost_log_manifest(&self) -> CostManifest {
        self.forward.manifest()
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }

    fn max_model_len(&self) -> u32 {
        self.rules.max_model_len
    }

    fn gpus_per_replica(&self) -> u16 {
        (self.rules.tp_size * self.rules.dp_size) as u16
    }

    fn num_attn_dp_groups(&self) -> u16 {
        self.rules.dp_size as u16
    }

    fn num_attn_shards(&self) -> u16 {
        self.rules.tp_size as u16
    }

    /// DSpark 在自己的 query pass 里 draft，mask query 不占目标模型批次的 token 预算（vLLM 的 `max_num_new_slots_for_drafting = 0`）。
    fn drafting_slots_per_request(&self) -> u32 {
        0
    }
}
