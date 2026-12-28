//! 层结构、forward、部署和 backend 设定，以及接到 `IterwiseUnifiedModel`。

use std::collections::BTreeMap;
use std::ops::Range;

use crate::contract::{IterwiseUnifiedModel, SpeculativeArchInput, SpeculativeUnifiedModel, UnifiedArchInput};
use crate::unison::model::deepseek_v41::engram_fetch::EngramFetch;
use crate::unison::model::deepseek_v41::config::{
    BoundedReplay, DeepseekV41CudaGraphs, DeepseekV41ModelCfg, DeepseekV41VllmParallel, LayerKind, mark_deepinfer_schedules,
};
use crate::unison::model::deepseek_v41::data_parallel::{DeepInferEngine, DeepseekV41VllmDpParallel};
use crate::unison::model::deepseek_v41::deepinfer_dflash::DflashDeepInfer;
use crate::unison::model::deepseek_v41::stages::DeepseekV41VllmPpParallel;
use crate::unison::model::deepseek_v41::dspark::{DsparkCfg, draft_model};
use crate::contract::kv_layout::KvCacheLayout;
use crate::common::Fabric;
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::expert_placement::SlotPlacement;
use crate::timing::kernels::*;
use crate::timing::{BackendDefaults, BuildError, CostManifest, Dim, LeafMetrics, PerfApiBridge, SlotInput};
use crate::unison::batch::BatchPredicate;
use crate::unison::compile::{CompiledProgram, LayerFolding};
use crate::unison::config_constants::ConfigConstants;
use crate::unison::dsl::{self, program, Extent, Recording, Tensor};
use crate::unison::op::{self, CommunicationGroup, ExpertGroup, ExpertParallelGroup, GemmOutput, SamplingFilters};

use super::attention::{AttentionBlock, DeepInferLayout, EngineLayout, Geometry, ResidualStream, SublayerInput, VllmLayout, ROWS};
use super::batch::{has_rows, BatchRules, DraftGroups, SpeculationRules, DRAFT, EVERY_ROW, HEAD_POST_ROWS, HEAD_ROWS, LATE, LOGITS_ROWS, RUNS, SCATTERS, SPLITS_AT_CUT};
use super::draft::{DeepInferSampler, Proposer, Speculation};
use super::engram::{self, EngramBlock};
use super::ffn::{MoeBlock, MoeExchange, RankLocal};
use crate::unison::model::deepseek_v41::config as deepseek_v41_config;
use crate::unison::model::deepseek_v41::data_parallel;
use crate::unison::model::deepseek_v41::dspark;
use crate::unison::model::deepseek_v41::deepinfer_dflash;

// ───────────────────────── 部署 ─────────────────────────

/// 怎么把一个模型摆到 GPU 上，和引擎用哪套 kernel。
#[derive(Clone, Debug)]
pub struct Deployment {
    pub geometry: Geometry,
    pub gpu_name: String,
    /// DP attention 的 rank 数；None 是一组请求。
    pub data_parallel: Option<u32>,
    pub moe: MoeExchange,
    /// 查 Engram 表时一个 rank 上的表有多少行；None 不建模查表。
    pub engram_table_rows: Option<u64>,
    /// Engram 的投影和写回算不算（[`EngramFetch::None`] 时不算）。
    pub engram_consumed: bool,
    pub replay: Option<BoundedReplay>,
    pub graphs: DeepseekV41CudaGraphs,
    pub kv_cache_layout: KvCacheLayout,
    pub gpus: u32,
    pub speculation: Option<Speculation>,
    /// DeepInfer 投机时 target 和 draft 的 graph 尺寸。
    pub deepinfer_graphs: Option<(Vec<u32>, Vec<u32>)>,
}

fn vllm_layout(serialize_streams: bool) -> EngineLayout {
    EngineLayout::Vllm(VllmLayout {
        padded_heads: deepseek_v41_config::PADDED_HEADS,
        swa_page_rows: deepseek_v41_config::SWA_BLOCK_SIZE,
        kv_block_size: deepseek_v41_config::KV_BLOCK_SIZE,
        ratio1_index_page_keys: deepseek_v41_config::RATIO1_INDEX_PAGE_FALLBACK,
        prefill_chunk_size: deepseek_v41_config::PREFILL_CHUNK_SIZE,
        serialize_streams,
    })
}

impl Deployment {
    /// 只写进录制的数学常数；draft 用自己的 config，这里不填。
    pub fn with_constants(mut self, constants: ConfigConstants) -> Self {
        self.geometry.constants = constants;
        self
    }

    /// vLLM：TP attention + 同一组 GPU 上的 EP 专家。
    pub fn tensor_parallel(model: &DeepseekV41ModelCfg, parallel: &DeepseekV41VllmParallel, demand: &ExpertDemand) -> Result<Self, BuildError> {
        // 能不能部署、图、replay 规则、KV 布局都是引擎的规则，和原 arch 用同一份。
        let engine = deepseek_v41_config::engine_rules(model, parallel, demand)?;
        Ok(Deployment {
            geometry: Geometry {
                model: model.clone(),
                hidden: Dim::param("hidden", model.hidden_size),
                hc: Dim::param("hc_mult", model.hc_mult),
                tensor_parallel: CommunicationGroup { rank_count: parallel.tp_size, fabric: Fabric::Nvlink },
                max_rank_rows: parallel.max_num_batched_tokens.max(engine.graphs.max_tokens()),
                max_model_len: parallel.max_model_len,
                max_num_batched_tokens: parallel.max_num_batched_tokens,
                constants: ConfigConstants::default(),
                engine: vllm_layout(parallel.serialize_streams),
            },
            gpu_name: parallel.gpu_name.clone(),
            data_parallel: None,
            moe: MoeExchange::TensorParallel { expert_ranks: parallel.ep_size, demand: demand.clone() },
            engram_table_rows: Some(deepseek_v41_config::ENGRAM_TABLE_ROWS_RANK0),
            engram_consumed: true,
            replay: engine.replay,
            graphs: engine.graphs,
            kv_cache_layout: engine.kv_cache_layout,
            gpus: parallel.tp_size,
            speculation: None,
            deepinfer_graphs: None,
        })
    }

    /// PP 的一个 stage：一个 GPU，attention 和专家都不切。replay、KV 布局按 stage 由 [`pipeline`](super::pipeline) 给。
    pub(super) fn single_gpu(model: &DeepseekV41ModelCfg, parallel: &DeepseekV41VllmPpParallel, demand: &ExpertDemand, fetch: EngramFetch, graphs: DeepseekV41CudaGraphs,
        kv_cache_layout: KvCacheLayout, replay: Option<BoundedReplay>) -> Self {
        let max_rank_rows = parallel.max_num_batched_tokens.max(graphs.max_tokens());
        Deployment {
            geometry: Geometry {
                model: model.clone(),
                hidden: Dim::param("hidden", model.hidden_size),
                hc: Dim::param("hc_mult", model.hc_mult),
                tensor_parallel: CommunicationGroup { rank_count: 1, fabric: Fabric::Nvlink },
                max_rank_rows,
                max_model_len: parallel.max_model_len,
                max_num_batched_tokens: parallel.max_num_batched_tokens,
                constants: ConfigConstants::default(),
                engine: if parallel.deepinfer.is_some() { deepinfer_layout(model, 1) } else { vllm_layout(false) },
            },
            gpu_name: parallel.gpu_name.clone(),
            data_parallel: None,
            moe: match &parallel.deepinfer {
                None => MoeExchange::TensorParallel { expert_ranks: 1, demand: demand.clone() },
                Some(engine) => MoeExchange::MegaMoe(mega_moe_group(model, engine, demand, 1, max_rank_rows)),
            },
            engram_table_rows: fetch.fetches().then_some(data_parallel::ENGRAM_TABLE_ROWS_TP1),
            engram_consumed: fetch != EngramFetch::None,
            replay,
            graphs,
            kv_cache_layout,
            gpus: 1,
            speculation: None,
            deepinfer_graphs: None,
        }
    }

    /// DP attention + EP 专家，vLLM 或 DeepInfer 的 kernel。
    pub fn data_parallel(model: &DeepseekV41ModelCfg, parallel: &DeepseekV41VllmDpParallel, demand: &ExpertDemand, fetch: EngramFetch) -> Result<Self, BuildError> {
        let engine = data_parallel::engine_rules(model, parallel, demand)?;
        let ranks = parallel.dp_size;
        let max_rank_rows = parallel.max_num_batched_tokens.max(engine.graphs.max_tokens());
        Ok(Deployment {
            geometry: Geometry {
                model: model.clone(),
                hidden: Dim::param("hidden", model.hidden_size),
                hc: Dim::param("hc_mult", model.hc_mult),
                tensor_parallel: CommunicationGroup { rank_count: 1, fabric: Fabric::Nvlink },
                max_rank_rows,
                max_model_len: parallel.max_model_len,
                max_num_batched_tokens: parallel.max_num_batched_tokens,
                constants: ConfigConstants::default(),
                engine: match &parallel.deepinfer {
                    None => vllm_layout(false),
                    Some(_) => deepinfer_layout(model, 1),
                },
            },
            gpu_name: parallel.gpu_name.clone(),
            data_parallel: Some(ranks),
            moe: match &parallel.deepinfer {
                None => MoeExchange::AllGather {
                    group: ExpertParallelGroup::new(ranks, Fabric::Nvlink, max_rank_rows * ranks),
                    demand: demand.clone(),
                },
                Some(engine) => MoeExchange::MegaMoe(mega_moe_group(model, engine, demand, ranks, max_rank_rows)),
            },
            engram_table_rows: (fetch.fetches() && parallel.deepinfer.is_none_or(|engine| engine.engram_fetch)).then_some(data_parallel::ENGRAM_TABLE_ROWS_TP1),
            engram_consumed: fetch != EngramFetch::None,
            replay: engine.replay,
            graphs: engine.graphs,
            kv_cache_layout: engine.kv_cache_layout,
            gpus: ranks,
            speculation: None,
            deepinfer_graphs: None,
        })
    }

    /// vLLM TP + DSpark。demand 是 target 按验证宽度统计的路由，draft_demand 是 draft 的专家的。
    pub fn tensor_parallel_dspark(model: &DeepseekV41ModelCfg, parallel: &DeepseekV41VllmParallel, demand: &ExpertDemand, dspark: &DsparkCfg, draft_demand: &ExpertDemand,
        draft_tokens: u32) -> Result<Self, BuildError> {
        let mut deployment = Self::tensor_parallel(model, parallel, demand)?;
        dspark::check_draft(dspark, draft_demand, draft_tokens)?;
        deployment.graphs = DeepseekV41CudaGraphs::new(&parallel.cudagraph_capture_sizes, deepseek_v41_config::MAX_NUM_SEQS, &[draft_tokens + 1]);
        deployment.kv_cache_layout = deepseek_v41_config::kv_cache_layout(model, parallel.tp_size, dspark.num_draft_layers);
        let draft = Geometry { model: draft_model(model, dspark), ..deployment.geometry.clone() };
        let moe = MoeExchange::TensorParallel { expert_ranks: parallel.ep_size, demand: draft_demand.clone() };
        deployment.speculation = Some(speculation(model, dspark, draft_tokens, draft, moe, None));
        Ok(deployment)
    }

    /// DP + DSpark（vLLM），或 DP + DFlash（DeepInfer，这时要给 dflash）。
    #[allow(clippy::too_many_arguments)]
    pub fn data_parallel_dspark(model: &DeepseekV41ModelCfg, parallel: &DeepseekV41VllmDpParallel, demand: &ExpertDemand, fetch: EngramFetch, dspark: &DsparkCfg,
        draft_demand: &ExpertDemand, draft_tokens: u32, dflash: Option<DflashDeepInfer>) -> Result<Self, BuildError> {
        let mut deployment = Self::data_parallel(model, parallel, demand, fetch)?;
        let rules = deepinfer_dflash::draft_rules(dspark, parallel, draft_demand, draft_tokens, dflash)?;
        if rules.is_none() {
            // DeepInfer's own layout already holds every MTP layer's window.
            deployment.kv_cache_layout = deepseek_v41_config::kv_cache_layout(model, 1, dspark.num_draft_layers);
        }
        let graphs = DeepseekV41CudaGraphs::new(&parallel.cudagraph_capture_sizes, deepseek_v41_config::MAX_NUM_SEQS, &[draft_tokens + 1]);
        let ranks = parallel.dp_size;
        let draft_cfg = draft_model(model, dspark);
        let mut draft = Geometry { model: draft_cfg.clone(), ..deployment.geometry.clone() };
        let (moe, sampler) = match (&parallel.deepinfer, dflash, rules) {
            (Some(deepinfer), Some(dflash), Some(rules)) => {
                // target 的一个 decode 请求是整个验证宽度的行；draft 仍是一行一个。
                deployment.geometry.engine = deepinfer_layout(model, draft_tokens + 1);
                draft.max_rank_rows = parallel.max_num_batched_tokens.max(*rules.target_graph_sizes.last().expect("graph 尺寸不会是空的"));
                deployment.deepinfer_graphs = Some((rules.target_graph_sizes, rules.draft_graph_sizes));
                // draft 从不强制均衡：每行按真实的路由走，EPLB 放冗余的专家。
                let draft_engine = DeepInferEngine { num_redundant_experts: dflash.draft_num_redundant_experts, force_load_balance: false, ..*deepinfer };
                let sampler = DeepInferSampler {
                    kept_logits: rules.kept_logits,
                    filters: SamplingFilters { top_p: dflash.sampling.top_p, top_k: dflash.sampling.top_k },
                    top_logprobs: dflash.sampling.top_logprobs,
                };
                (MoeExchange::MegaMoe(mega_moe_group(&draft_cfg, &draft_engine, draft_demand, ranks, draft.max_rank_rows)), Some(sampler))
            }
            _ => {
                draft.max_rank_rows = parallel.max_num_batched_tokens.max(graphs.max_tokens());
                let group = ExpertParallelGroup::new(ranks, Fabric::Nvlink, draft.max_rank_rows * ranks);
                (MoeExchange::AllGather { group, demand: draft_demand.clone() }, None)
            }
        };
        deployment.graphs = graphs;
        deployment.speculation = Some(speculation(model, dspark, draft_tokens, draft, moe, sampler));
        Ok(deployment)
    }

    pub fn batch_rules(&self) -> BatchRules {
        BatchRules {
            data_parallel: self.data_parallel,
            graphs: self.graphs.clone(),
            max_model_len: self.geometry.max_model_len,
            sliding_window: self.geometry.model.sliding_window,
            replay: self.replay,
            speculation: self.speculation.as_ref().map(|speculation| SpeculationRules {
                draft_tokens: speculation.draft_tokens,
                kv_groups: speculation.kv_groups,
                max_num_batched_tokens: self.geometry.max_num_batched_tokens,
                deepinfer_graphs: self.deepinfer_graphs.clone(),
            }),
        }
    }

    pub fn is_deepinfer(&self) -> bool {
        self.geometry.vllm().is_none()
    }

    /// 每层的类型。DeepInfer 每步只建一次的 schedule 记在第一个用到它的层上。
    fn layer_kinds(&self, layers: Range<u32>) -> Vec<LayerKind> {
        let mut kinds: Vec<(u32, LayerKind)> = layers.map(|layer| (layer, self.geometry.model.layer_kind(layer))).collect();
        if self.is_deepinfer() {
            mark_deepinfer_schedules(&mut kinds);
        }
        kinds.into_iter().map(|(_, kind)| kind).collect()
    }

    /// 只给录制里真有的调用名写设定（一个 PP stage 不一定有 indexer 或头）。
    pub fn backend_defaults(&self, recording: &Recording) -> BackendDefaults {
        let call = |defaults: BackendDefaults, name: &'static str, backends: &'static [&'static str]| {
            if recording.calls.iter().any(|call| call.name == name) { defaults.call(name, backends) } else { defaults }
        };
        let defaults = BackendDefaults::new()
            .kind::<ElementwiseSpec>(deepseek_v41_config::ELEMENTWISE_BACKENDS)
            .kind::<GemmFp32OutputSpec>(deepseek_v41_config::FP32_GEMM_BACKENDS)
            .kind::<EngramLookupSpec>(deepseek_v41_config::ENGRAM_LOOKUP_BACKENDS)
            .kind::<AllReduceFusionSpec>(deepseek_v41_config::ALL_REDUCE_BACKENDS)
            .kind::<AllReduceSpec>(deepseek_v41_config::ALL_GATHER_PROXY_BACKENDS)
            .kind::<Nvfp4FusedMoeSpec>(deepseek_v41_config::MOE_BACKENDS)
            .kind::<MoeEpQuantizedAllGatherSpec>(data_parallel::COLLECTIVE_BACKENDS)
            .kind::<MoeEpReduceScatterSpec>(data_parallel::COLLECTIVE_BACKENDS);
        if self.is_deepinfer() {
            let defaults = call(defaults, "draft.head.lm_head", data_parallel::DEEPINFER_LM_HEAD_BACKENDS);
            let defaults = call(defaults, "head.lm_head", data_parallel::DEEPINFER_LM_HEAD_BACKENDS);
            let defaults = call(defaults, "attn.kv.window_copy", data_parallel::DEEPINFER_MEMCPY_BACKENDS);
            return defaults
                .kind::<DeepSelectLogitsTopkSpec>(data_parallel::DEEPINFER_TOPK_BACKENDS)
                .kind::<FusedSampleSpec>(deepinfer_dflash::DEEPINFER_SAMPLE_BACKENDS)
                .kind::<GemmFp32AccumulateSpec>(data_parallel::DEEPINFER_LM_HEAD_BACKENDS)
                .kind::<SingleGemmSpec>(data_parallel::DEEPINFER_GEMM_BACKENDS)
                .kind::<BatchedGemmSpec>(data_parallel::DEEPINFER_WO_A_BACKENDS)
                .kind::<MegaMhcSpec>(data_parallel::DEEPINFER_MEGA_MHC_BACKENDS)
                .kind::<MhcPostSpec>(data_parallel::DEEPINFER_MHC_UNFUSED_BACKENDS)
                .kind::<MhcShiftedPreSpec>(data_parallel::DEEPINFER_MHC_UNFUSED_BACKENDS)
                .kind::<EngramGateSpec>(data_parallel::DEEPINFER_ENGRAM_GATE_BACKENDS)
                .kind::<RmsNormMxfp8Spec>(data_parallel::DEEPINFER_KV_BACKENDS)
                .kind::<FusedNormRopeCastSpec>(data_parallel::DEEPINFER_KV_BACKENDS)
                .kind::<PagedKvCacheLoadSpec>(data_parallel::DEEPINFER_KV_BACKENDS)
                .kind::<PagedKvCacheStoreSpec>(data_parallel::DEEPINFER_KV_BACKENDS)
                .kind::<ExpandSwaIndexSpec>(data_parallel::DEEPINFER_KV_BACKENDS)
                .kind::<CompressStatePrefillSpec>(data_parallel::DEEPINFER_KV_BACKENDS)
                .kind::<CandidateCompactLensSpec>(data_parallel::DEEPINFER_KV_BACKENDS)
                .kind::<CandidateIndexRestoreSpec>(data_parallel::DEEPINFER_KV_BACKENDS)
                .kind::<KvIndexCatSpec>(data_parallel::DEEPINFER_KV_BACKENDS)
                .kind::<MqaLogitsPrefillChunkSpec>(data_parallel::DEEPINFER_INDEX_LOGITS_BACKENDS)
                .kind::<CandidateBlockMaxSpec>(data_parallel::DEEPINFER_CANDIDATE_BLOCK_MAX_BACKENDS)
                .kind::<DeepSelectTopkSpec>(data_parallel::DEEPINFER_TOPK_BACKENDS)
                .kind::<DsaPagedMqaLogitsDecodeSpec>(data_parallel::DEEPINFER_INDEX_DECODE_LOGITS_BACKENDS)
                .kind::<SparseMlaNormRopeCastPrefillSpec>(data_parallel::DEEPINFER_PREFILL_ATTN_BACKENDS)
                .kind::<CompressedSparseMlaRopeCastSpec>(data_parallel::DEEPINFER_DECODE_ATTN_BACKENDS)
                .kind::<MegaGateSpec>(data_parallel::DEEPINFER_MEGA_GATE_BACKENDS)
                .kind::<MegaMoeSpec>(data_parallel::DEEPINFER_MEGA_MOE_BACKENDS);
        }
        let defaults = defaults
            .kind_with_dtype::<SingleGemmSpec>(DType::Mxfp8E4m3, deepseek_v41_config::MXFP8_GEMM_BACKENDS)
            .kind_with_dtype::<SingleGemmSpec>(DType::Bf16, deepseek_v41_config::LM_HEAD_BACKENDS)
            .kind::<BatchedGemmSpec>(deepseek_v41_config::WO_A_BACKENDS)
            .kind::<MhcFusedPostPreRmsNormSpec>(deepseek_v41_config::MHC_BACKENDS)
            .kind::<MhcPreRmsNormSpec>(deepseek_v41_config::MHC_TILELANG_BACKENDS)
            .kind::<QPadKvRopeMxfp8InsertSpec>(deepseek_v41_config::KV_INSERT_BACKENDS)
            .kind::<DsaMqaLogitsPrefillSpec>(deepseek_v41_config::INDEX_LOGITS_BACKENDS)
            .kind::<DsaPagedMqaLogitsDecodeSpec>(deepseek_v41_config::INDEX_LOGITS_BACKENDS)
            .kind::<CompressedSparseMlaRopeCastSpec>(deepseek_v41_config::MEGA_ATTN_BACKENDS);
        // 前三个的输入由前一个 kernel 量化好，GEMM 不再量化。
        [
            ("attn.wq_b", deepseek_v41_config::MXFP8_PREQUANTIZED_GEMM_BACKENDS),
            ("attn.indexer.wq_b", deepseek_v41_config::MXFP8_PREQUANTIZED_GEMM_BACKENDS),
            ("attn.wo_b", deepseek_v41_config::MXFP8_PREQUANTIZED_GEMM_BACKENDS),
            ("attn.mhc_overlap.post", deepseek_v41_config::MHC_TILELANG_BACKENDS),
            ("ffn.mhc_overlap.post", deepseek_v41_config::MHC_TILELANG_BACKENDS),
            ("attn.decode_swapab", deepseek_v41_config::SWAPAB_ATTN_BACKENDS),
        ].into_iter().fold(defaults, |defaults, (name, backends)| call(defaults, name, backends))
    }
}

fn speculation(model: &DeepseekV41ModelCfg, dspark: &DsparkCfg, draft_tokens: u32, geometry: Geometry, moe: MoeExchange, deepinfer_sampler: Option<DeepInferSampler>) -> Speculation {
    let kv = deepseek_v41_config::kv_groups(model, dspark.num_draft_layers);
    Speculation { dspark: dspark.clone(), draft_tokens, geometry, moe, kv_groups: DraftGroups { kv, draft_kv: dspark.num_draft_layers.min(kv.swa) }, deepinfer_sampler }
}

pub fn deepinfer_layout(model: &DeepseekV41ModelCfg, decode_rows_per_request: u32) -> EngineLayout {
    EngineLayout::DeepInfer(DeepInferLayout {
        kv_page_tokens: data_parallel::DEEPINFER_BLOCK_SIZE,
        swa_ring_rows: model.sliding_window + data_parallel::DEEPINFER_BACKTRACKING_TOKENS,
        decode_rows_per_request,
    })
}

/// DeepInfer 的专家组：路由按 prefill 块成段抽，不均衡按全部层的分布测。
pub fn mega_moe_group(model: &DeepseekV41ModelCfg, engine: &DeepInferEngine, demand: &ExpertDemand, ranks: u32, max_rank_rows: u32) -> ExpertGroup {
    let demand = engine.prefill_chunk_tokens.map_or_else(|| demand.clone(), |chunk| demand.with_group_size(chunk));
    let num_redundant = engine.num_redundant_experts;
    ExpertGroup {
        swiglu_limit: None,
        rank_count: ranks,
        num_experts: model.num_experts,
        experts_per_token: model.top_k,
        intermediate: Dim::param("moe_intermediate", model.moe_intermediate_size),
        scoring: "sqrtsoftplus".into(),
        skew_demand: Some(demand.clone()),
        demand,
        placement: if engine.force_load_balance { SlotPlacement::ForcedBalance { num_redundant } } else { SlotPlacement::Eplb { num_redundant } },
        max_rows_per_rank: max_rank_rows,
    }
}

// ───────────────────────── 模型 ─────────────────────────

pub(super) struct DecoderLayer {
    engram: Option<EngramBlock>,
    pub attention: AttentionBlock,
    ffn: MoeBlock,
}

/// 一个 rank 走到某一层时手里的东西。
#[derive(Clone)]
pub(super) struct RankState {
    pub stream: ResidualStream,
    /// 还没用的 Engram 条目：(层, 条目)。
    pub engram: Vec<(u32, Tensor)>,
}

/// 一个程序里的层：整个模型，或一个 PP stage 的几段。
pub struct DeepseekV41 {
    pub(super) deployment: Deployment,
    pub(super) layers: BTreeMap<usize, DecoderLayer>,
    /// 含第一层的程序才有。
    embedding: Option<Tensor>,
    /// 含最后一层的程序才有。
    head: Option<HeadWeights>,
    proposer: Option<Proposer>,
}

struct HeadWeights {
    final_norm: Tensor,
    lm_head: Tensor,
}

impl DeepseekV41 {
    pub fn new(deployment: Deployment) -> Self {
        let layers = 0..deployment.geometry.model.num_layers;
        Self::with_segments(deployment, &[layers])
    }

    /// 只有这几段层。DeepInfer 每步建一次的 schedule 各段各建一次（每段是一次单独的 forward）。
    pub(super) fn with_segments(deployment: Deployment, segments: &[Range<u32>]) -> Self {
        let geometry = &deployment.geometry;
        let model = &geometry.model;
        let cut = deployment.replay.map(|rule| rule.cut_layer);
        let mut layers = BTreeMap::new();
        for segment in segments {
            for (kind, layer) in deployment.layer_kinds(segment.clone()).into_iter().zip(segment.clone()) {
                let name = format!("layers.{layer}");
                layers.insert(layer as usize, DecoderLayer {
                    engram: kind.engram.then(|| EngramBlock::new(&format!("{name}.engram"), geometry, deployment.engram_consumed)),
                    attention: AttentionBlock::new(&format!("{name}.attention"), geometry, kind, layer == 0 || cut == Some(layer)),
                    ffn: MoeBlock::new(&format!("{name}.ffn"), layer, geometry, &deployment.moe),
                });
            }
        }
        let vocab_table = |name: &str| dsl::parameter(name, vec![Dim::lit(model.vocab_size / geometry.tensor_parallel.rank_count), geometry.hidden.clone()], DType::Bf16);
        let is_last = layers.contains_key(&(model.num_layers as usize - 1));
        DeepseekV41 {
            embedding: layers.contains_key(&0).then(|| vocab_table("embedding.weight")),
            head: is_last.then(|| HeadWeights {
                final_norm: dsl::parameter("head.final_norm.weight", vec![geometry.hidden.clone()], DType::Bf16),
                lm_head: vocab_table("head.lm_head.weight"),
            }),
            proposer: deployment.speculation.as_ref().map(Proposer::new),
            layers,
            deployment,
        }
    }

    /// 每个 DP rank 在自己的批次上跑一段；一组请求时就是当前批次。
    pub(super) fn on_ranks<Output>(&self, mut region: impl FnMut(usize) -> Output) -> Vec<Output> {
        match self.deployment.data_parallel {
            Some(ranks) => dsl::per_rank_with_local_batch(ranks, |rank| region(rank as usize)),
            None => vec![region(0)],
        }
    }

    #[program("forward")]
    pub fn forward(&self) {
        let cut = self.deployment.replay.map_or(self.layers.len(), |rule| rule.cut_layer as usize);
        let mut states = self.first_layer();
        let mut draft_sources = vec![Vec::new(); states.len()];
        self.keep_draft_sources(0, &states, &mut draft_sources);
        for layer in 1..cut {
            states = self.layer(layer, &states, None);
            self.keep_draft_sources(layer, &states, &mut draft_sources);
        }
        if cut < self.layers.len() {
            dsl::on_batch(LATE, || for layer in cut..self.layers.len() {
                states = self.layer(layer, &states, (layer == cut).then(|| &self.layers[&layer].attention));
                self.keep_draft_sources(layer, &states, &mut draft_sources);
            });
        }
        let logits = self.on_ranks(|rank| self.head(states[rank].stream, &draft_sources[rank]));
        if let Some(proposer) = &self.proposer {
            dsl::on_batch(DRAFT, || self.propose(proposer, &logits, &draft_sources));
        }
        dsl::output_port("logits", logits);
    }

    /// 第一层，前面是 embedding 和 n-gram 哈希，交换之前把 Engram 表查完（和主路径争同一块 GPU，所以串行）。
    pub(super) fn first_layer(&self) -> Vec<RankState> {
        let runs = BatchPredicate::flag(RUNS);
        dsl::in_layer(0, || {
            let ranks = self.on_ranks(|_| dsl::when(&runs, || {
                let token_ids = dsl::input_port("token_ids", vec![Extent::BatchRows(ROWS), Extent::Fixed(Dim::lit(1))], DType::Fp32, false);
                let embedded = self.embed("prologue", token_ids);
                let hash_ids = self.holds_engram().then(|| self.engram_hash());
                let mut state = RankState { stream: self.deployment.geometry.open_stream(embedded), engram: Vec::new() };
                let local = self.before_exchange(0, &mut state, false);
                state.engram = hash_ids.map_or(Vec::new(), |hash_ids| self.engram_entries(hash_ids));
                (state, local)
            }));
            exchange(&self.layers[&0].ffn, ranks)
        })
    }

    /// 后面的一层。cut 层（is_cut）时给出 cut 的 attention：先在分界处写 KV、收集。
    pub(super) fn layer(&self, layer: usize, states: &[RankState], cut: Option<&AttentionBlock>) -> Vec<RankState> {
        dsl::in_layer(layer, || {
            let ranks = self.on_ranks(|rank| {
                let mut state = states[rank].clone();
                if let Some(attention) = cut {
                    state.stream = self.cut(attention, state.stream);
                }
                dsl::when(&BatchPredicate::flag(RUNS), || {
                    let local = self.before_exchange(layer, &mut state, self.is_cut(layer));
                    (state, local)
                })
            });
            exchange(&self.layers[&layer].ffn, ranks)
        })
    }

    fn is_cut(&self, layer: usize) -> bool {
        self.deployment.replay.is_some_and(|rule| rule.cut_layer as usize == layer)
    }

    /// draft 的 KV 由选定的几层之后的残差流投影出来。
    fn keep_draft_sources(&self, layer: usize, states: &[RankState], sources: &mut [Vec<Tensor>]) {
        if self.deployment.speculation.as_ref().is_some_and(|speculation| speculation.dspark.target_layer_ids.contains(&(layer as u32))) {
            sources.iter_mut().zip(states).for_each(|(kept, state)| kept.push(state.stream.streams));
        }
    }

    pub(super) fn has_head(&self) -> bool {
        self.head.is_some()
    }

    pub(super) fn holds_engram(&self) -> bool {
        self.layers.values().any(|layer| layer.engram.is_some())
    }

    /// n-gram 哈希：每个头一个 int64 ID，用两个 4 字节表示。每行看自己和前几个 token。
    pub(super) fn engram_hash(&self) -> Tensor {
        let geometry = &self.deployment.geometry;
        let model = &geometry.model;
        // 引擎在模型前备好（DeepInfer 的 gather_engram_tokens 在准备输入时跑，投机的部署里记在 plumbing）。
        let window = dsl::input_port("prologue.ngram_window", geometry.row(model.engram_lookback_depth + 1), DType::Fp32, false);
        op::row_stream("prologue.engram_hash", ROWS, &[window], &[("ids", vec![Dim::lit(2 * model.engram_hash_heads)], DType::Fp32)])[0]
    }

    /// 词表按 TP 切开：各自查自己的一段，再相加。
    pub(super) fn embed(&self, prefix: &str, token_ids: Tensor) -> Tensor {
        let geometry = &self.deployment.geometry;
        let output = [("output", vec![geometry.hidden.clone()], DType::Bf16)];
        let embedded = op::row_stream(&format!("{prefix}.embedding"), ROWS, &[token_ids, self.embedding.expect("含第一层的程序才有 embedding")], &output)[0];
        geometry.all_reduce(&format!("{prefix}.embedding_all_reduce"), embedded)
    }

    /// 这个程序里的 Engram 层的条目。
    pub(super) fn engram_entries(&self, hash_ids: Tensor) -> Vec<(u32, Tensor)> {
        let geometry = &self.deployment.geometry;
        geometry.model.engram_layer_ids.iter().filter(|&&layer| self.layers.contains_key(&(layer as usize))).map(|&layer| (layer, match self.deployment.engram_table_rows {
            Some(table_rows) => engram::lookup(layer, geometry, hash_ids, table_rows),
            None => engram::fetch_not_priced(layer, geometry, hash_ids, self.deployment.engram_consumed),
        })).collect()
    }

    /// 一层里各 rank 自己跑的部分：Engram、attention、FFN 到交换之前（TP 时是整个 FFN）。
    fn before_exchange(&self, layer: usize, state: &mut RankState, is_cut: bool) -> Option<RankLocal> {
        let block = &self.layers[&layer];
        let after_engram = block.engram.as_ref().map(|engram| {
            let entries = state.engram.iter().find(|(owner, _)| *owner as usize == layer).expect("Engram 层的条目在第一层查好").1;
            engram.forward(&self.deployment.geometry, &mut state.stream, entries)
        });
        sublayers(&block.attention, &block.ffn, &mut state.stream, after_engram, is_cut)
    }

    /// replay 的分界：cut 层先对 cut 之前的全部行写一遍 KV，再把每个请求留下的行收集成 replay 批次。不分开的一步什么都不做。
    pub(super) fn cut(&self, attention: &AttentionBlock, stream: ResidualStream) -> ResidualStream {
        let geometry = &self.deployment.geometry;
        let runs = BatchPredicate::flag(RUNS);
        let splits = BatchPredicate::flag(SPLITS_AT_CUT);
        let gathered = dsl::when(&splits, || {
            dsl::on_batch(EVERY_ROW, || dsl::when(&runs, || attention.write_kv(stream)));
            // 每行另有一个 int64 位置和一个 int32 token ID。
            let position_and_id = dsl::input_port("replay.position_and_id", geometry.row(3), DType::Fp32, false);
            // 每个请求留最后 window 行：在 cut 之前的行里不相连。
            let last_rows = |value: Tensor, name: &str| dsl::view_with_rows(value, ROWS, name);
            let moved = [
                last_rows(stream.pending, "replay.last_pending"), last_rows(stream.streams, "replay.last_streams"), last_rows(stream.mixes, "replay.last_mixes"), position_and_id,
            ];
            let outputs = [
                ("pending", vec![geometry.hidden.clone()], DType::Bf16),
                ("streams", geometry.stream_row(), DType::Bf16),
                ("mixes", vec![stream.mixes.last_dim()], DType::Fp32),
                ("position_and_id", vec![Dim::lit(3)], DType::Fp32),
            ];
            dsl::when(&runs, || op::row_stream("replay.gather", ROWS, &moved, &outputs))
        });
        geometry.define_mix_parts(gathered[2]);
        ResidualStream {
            pending: dsl::select(&splits, gathered[0], stream.pending, "replay.pending"),
            streams: dsl::select(&splits, gathered[1], stream.streams, "replay.streams"),
            mixes: {
                let mixes = dsl::select(&splits, gathered[2], stream.mixes, "replay.mixes");
                geometry.define_mix_parts(mixes);
                mixes
            },
            // cut 层自己选下标，留下的行不用 cut 之前的。
            selected_index: None,
        }
    }

    /// 写回最后一个 FFN、合并 hc 路、norm、lm_head。replay 的行先写回整个批次。draft_sources 是给 draft 的那几层之后的残差流。
    pub(super) fn head(&self, last: ResidualStream, draft_sources: &[Tensor]) -> Tensor {
        let geometry = &self.deployment.geometry;
        // 最后一层跑的行：replay 时是 cut 之后留下的那些，否则是全部行。
        let late_rows = |value: Tensor, name: &str| dsl::view_with_rows(value, HEAD_POST_ROWS, name);
        let last = ResidualStream { streams: late_rows(last.streams, "head.late_streams"), pending: late_rows(last.pending, "head.late_pending"), ..last };
        let pre = late_rows(dsl::part(last.mixes, "pre"), "head.late_pre");
        let mut streams = dsl::when(&has_rows(HEAD_POST_ROWS), || geometry.standalone_post("head.mhc_post", HEAD_POST_ROWS, &last));
        let mut joined_pre = dsl::view_with_rows(pre, HEAD_ROWS, "head.pre");
        if self.deployment.replay.is_some() {
            let scatters = BatchPredicate::flag(SCATTERS);
            let mut moved = vec![streams, pre];
            let mut outputs = vec![("streams", geometry.stream_row(), DType::Bf16), ("pre", vec![Dim::lit(geometry.model.hc_mult)], DType::Fp32)];
            if let Some(speculation) = &self.deployment.speculation {
                // 给 draft 的那几层都在 cut 之后：合并好的 hidden 也要写回整个批次，每层一行。
                let row = vec![Dim::lit(speculation.dspark.target_layer_ids.len() as u32), geometry.hidden.clone()];
                let shape = std::iter::once(Extent::BatchRows(ROWS)).chain(row.iter().cloned().map(Extent::Fixed)).collect();
                moved.push(dsl::omitted_writer("replay.draft_hidden", draft_sources, shape, DType::Bf16,
                    "each of these layers averages its residual paths on the rows that ran, before they are scattered; the averaging is priced later, on the draft's rows"));
                outputs.push(("draft_hidden", row, DType::Bf16));
            }
            let scattered = dsl::when(&scatters, || op::row_stream("replay.scatter", ROWS, &moved, &outputs));
            let kept = dsl::view_with_rows(streams, ROWS, "head.streams");
            streams = dsl::select(&scatters, scattered[0], kept, "head.joined_streams");
            joined_pre = dsl::select(&scatters, scattered[1], dsl::view_with_rows(pre, ROWS, "head.kept_pre"), "head.joined_pre");
        }
        self.logits("head", streams, joined_pre)
    }

    /// draft 用同一个头，每行都要 logits。
    pub(super) fn draft_head(&self, last: ResidualStream) -> Tensor {
        let streams = self.deployment.geometry.standalone_post("draft.head.mhc_post", HEAD_POST_ROWS, &last);
        self.logits("draft.head", streams, dsl::part(last.mixes, "pre"))
    }

    fn logits(&self, prefix: &str, streams: Tensor, pre: Tensor) -> Tensor {
        let geometry = &self.deployment.geometry;
        let weights = self.head.as_ref().expect("含最后一层的程序才有头");
        let normed = dsl::when(&has_rows(HEAD_ROWS), || {
            let output = [("output", vec![geometry.hidden.clone()], DType::Bf16)];
            let collapsed = op::row_stream(&format!("{prefix}.hc_collapse"), HEAD_ROWS, &[streams, pre], &output)[0];
            op::row_stream(&format!("{prefix}.final_norm"), HEAD_ROWS, &[collapsed, weights.final_norm], &output)[0]
        });
        dsl::when(&has_rows(LOGITS_ROWS), || {
            let selected = dsl::view_with_rows(normed, LOGITS_ROWS, &format!("{prefix}.selected"));
            if self.deployment.is_deepinfer() {
                return op::gemm_fp32_output(&format!("{prefix}.lm_head"), selected, weights.lm_head);
            }
            let local = op::gemm(&format!("{prefix}.lm_head"), selected, weights.lm_head.transposed(), GemmOutput::New);
            if geometry.tensor_parallel.rank_count == 1 {
                return local;
            }
            op::all_gather_as_all_reduce(&format!("{prefix}.logits_all_gather"), local, geometry.tensor_parallel)
        })
    }
}

/// 一层里各 rank 自己跑的部分：attention、FFN 到交换之前（TP 时是整个 FFN）。
pub(super) fn sublayers(attention: &AttentionBlock, ffn: &MoeBlock, stream: &mut ResidualStream, after_engram: Option<SublayerInput>, is_cut: bool) -> Option<RankLocal> {
    attention.forward(stream, after_engram, is_cut);
    if ffn.is_rank_local() {
        ffn.forward(stream);
        return None;
    }
    Some(ffn.rank_local(stream))
}

/// 跨 rank 的一段（TP 没有）。
pub(super) fn exchange(ffn: &MoeBlock, ranks: Vec<(RankState, Option<RankLocal>)>) -> Vec<RankState> {
    let (mut states, locals): (Vec<RankState>, Vec<_>) = ranks.into_iter().unzip();
    let locals: Vec<_> = locals.into_iter().flatten().collect();
    if !locals.is_empty() {
        let mut streams: Vec<ResidualStream> = states.iter().map(|state| state.stream).collect();
        dsl::when(&BatchPredicate::flag(RUNS), || ffn.exchange(&locals, &mut streams));
        states.iter_mut().zip(streams).for_each(|(state, stream)| state.stream = stream);
    }
    states
}

// ───────────────────────── 编译和求值 ─────────────────────────

/// 不投机的 DeepSeek-V4.1。
pub struct DeepseekV41Model {
    pub deployment: Deployment,
    rules: BatchRules,
    pub compiled: CompiledProgram,
}

impl DeepseekV41Model {
    pub fn build(name: &str, deployment: Deployment, bridge: &PerfApiBridge) -> Result<Self, BuildError> {
        let recording = dsl::record(&deployment.gpu_name, || {
            dsl::provide_row_counts(super::batch::PROVIDED_ROW_COUNTS);
            DeepseekV41::new(deployment.clone()).forward();
        });
        let compiled = CompiledProgram::build(&recording, "forward", name, LayerFolding::AllIdentical, &deployment.backend_defaults(&recording), bridge)?;
        Ok(DeepseekV41Model { rules: deployment.batch_rules(), deployment, compiled })
    }

    pub fn rules(&self) -> &BatchRules {
        &self.rules
    }
}

impl IterwiseUnifiedModel for DeepseekV41Model {
    fn back_pass_window(&self) -> Option<u32> {
        self.deployment.data_parallel.and(self.deployment.replay).map(|rule| rule.window)
    }

    fn check_input(&self, batch: &UnifiedArchInput) -> Result<(), String> {
        self.rules.iteration_batch(batch).map(|_| ())
    }

    fn eval_iter(&self, batch: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        let batch = self.rules.iteration_batch(batch).unwrap_or_else(|reason| panic!("invalid DeepSeek-V4.1 input: {reason}"));
        self.compiled.eval(&batch, slots, scratch)
    }

    fn eval_iter_with_inputs(&self, batch: &UnifiedArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>, inputs: &mut Vec<SlotInput>) -> LeafMetrics {
        let batch = self.rules.iteration_batch(batch).unwrap_or_else(|reason| panic!("invalid DeepSeek-V4.1 input: {reason}"));
        inputs.clear();
        self.compiled.eval_with_inputs(&batch, slots, scratch, inputs)
    }

    fn cost_log_manifest(&self) -> CostManifest {
        self.compiled.manifest()
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.deployment.kv_cache_layout.clone()
    }

    fn gpus_per_replica(&self) -> u16 {
        self.deployment.gpus as u16
    }

    fn num_attn_dp_groups(&self) -> u16 {
        self.deployment.data_parallel.unwrap_or(1) as u16
    }

    fn num_attn_shards(&self) -> u16 {
        self.deployment.geometry.tensor_parallel.rank_count as u16
    }
}

/// 投机解码的 DeepSeek-V4.1（DSpark 或 DFlash）。
pub struct DeepseekV41SpeculativeModel {
    pub deployment: Deployment,
    rules: BatchRules,
    pub compiled: CompiledProgram,
}

impl DeepseekV41SpeculativeModel {
    pub fn build(name: &str, deployment: Deployment, bridge: &PerfApiBridge) -> Result<Self, BuildError> {
        assert!(deployment.speculation.is_some(), "部署没有投机");
        let DeepseekV41Model { deployment, rules, compiled } = DeepseekV41Model::build(name, deployment, bridge)?;
        Ok(DeepseekV41SpeculativeModel { deployment, rules, compiled })
    }

    pub fn rules(&self) -> &BatchRules {
        &self.rules
    }

    pub(super) fn valid_batch(&self, input: &SpeculativeArchInput) -> crate::unison::batch::IterationBatch {
        self.rules.speculative_batch(input).unwrap_or_else(|reason| panic!("invalid speculative DeepSeek-V4.1 input: {reason}"))
    }
}

impl SpeculativeUnifiedModel for DeepseekV41SpeculativeModel {
    fn check_input(&self, batch: &SpeculativeArchInput) -> Result<(), String> {
        self.rules.speculative_batch(batch).map(|_| ())
    }

    fn eval_speculative_iter(&self, batch: &SpeculativeArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        self.compiled.eval(&self.valid_batch(batch), slots, scratch)
    }

    fn eval_speculative_iter_with_inputs(&self, batch: &SpeculativeArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>) -> LeafMetrics {
        inputs.clear();
        self.compiled.eval_with_inputs(&self.valid_batch(batch), slots, scratch, inputs)
    }

    fn cost_log_manifest(&self) -> CostManifest {
        self.compiled.manifest()
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.deployment.kv_cache_layout.clone()
    }

    fn max_model_len(&self) -> u32 {
        self.rules.max_model_len
    }

    fn gpus_per_replica(&self) -> u16 {
        self.deployment.gpus as u16
    }

    fn num_attn_dp_groups(&self) -> u16 {
        self.deployment.data_parallel.unwrap_or(1) as u16
    }

    fn num_attn_shards(&self) -> u16 {
        self.deployment.geometry.tensor_parallel.rank_count as u16
    }
}
