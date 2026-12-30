//! The one forward of all deployments ([`DeepseekV41`]), how each places it on GPUs and picks kernels ([`Deployment`]), and the models
//! the workers run.

pub mod draft;
pub mod plumbing;
#[cfg(test)]
mod draft_tests;
#[cfg(test)]
pub(super) mod launch_tests;
#[cfg(test)]
mod speculative_tests;
#[cfg(test)]
mod test_support;
#[cfg(test)]
pub(super) mod tests;

use std::collections::BTreeMap;
use std::ops::Range;

use contract::{IterwiseUnifiedModel, SpeculativeArchInput, SpeculativeUnifiedModel, UnifiedArchInput};
use crate::kv_layout;
use crate::config::{DeepseekV41ModelCfg, LayerKind, mark_deepinfer_schedules};
use crate::layers::engram;
use crate::layers::attention::{AttentionBlock, DeepInferLayout, EngineLayout, Geometry, ResidualStream, SublayerInput, VllmLayout, ROWS};
use crate::layers::engram::EngramBlock;
use crate::layers::ffn::{MoeBlock, MoeExchange, RankLocal};
use crate::programs::whole_model::draft::{DeepInferSampler, Proposer, Speculation};
use crate::rules::{data_parallel, deepinfer_dflash, dspark, vllm};
use crate::rules::batch::{
    BatchRules, DraftGroups, SpeculationRules, has_rows, DRAFT, EVERY_ROW, HEAD_POST_ROWS, HEAD_ROWS, LATE, LOGITS_ROWS, RUNS, SCATTERS,
    SPLITS_AT_CUT,
};
use crate::rules::data_parallel::{DeepInferEngine, DeepseekV41VllmDpParallel};
use crate::rules::deepinfer_dflash::DflashDeepInfer;
use crate::rules::dspark::{DsparkCfg, draft_model};
use crate::rules::engram_fetch::EngramFetch;
use crate::rules::pipeline::DeepseekV41VllmPpParallel;
use crate::rules::vllm::{BoundedReplay, DeepseekV41CudaGraphs, DeepseekV41VllmParallel};
use contract::kv_layout::KvCacheLayout;
use common::Fabric;
use kernel::bridge::DType;
use kernel::expert_demand::ExpertDemand;
use kernel::expert_placement::SlotPlacement;
use kernel::kernels::*;
use kernel::{BackendDefaults, BuildError, CostManifest, Dim, LeafMetrics, PerfApiBridge, SlotInput};
use language::batch::BatchPredicate;
use language::compile::{CompiledProgram, LayerFolding};
use language::config_constants::ConfigConstants;
use language::dsl::{self, program, Extent, Recording, Stash, Tensor};
use op::{self, CommunicationGroup, ExpertGroup, ExpertParallelGroup, GemmOutput, SamplingFilters};


// ───────────────────────── Deployment ─────────────────────────

/// The DP target and proposer share a MoE backend. vLLM keeps its own
/// graph sizes, mHC and sampler even when it uses DeepGEMM for the MoE.
#[derive(Clone, Copy, Debug)]
pub enum DpSpeculation {
    Dspark,
    DsparkMegaMoe { target_redundant: u32, draft_redundant: u32, prefill_chunk_tokens: u32 },
    Dflash(DflashDeepInfer),
}

/// How a model is placed on GPUs, and which engine's kernels it runs.
#[derive(Clone, Debug)]
pub struct Deployment {
    pub geometry: Geometry,
    pub gpu_name: String,
    /// Number of DP attention ranks; None means one group of requests.
    pub data_parallel: Option<u32>,
    pub moe: MoeExchange,
    /// Rows of one rank's Engram table when the lookup is modeled; None does not model it.
    pub engram_table_rows: Option<u64>,
    /// Whether Engram's projection and write-back are priced (not with [`EngramFetch::None`]).
    pub engram_consumed: bool,
    pub replay: Option<BoundedReplay>,
    pub graphs: DeepseekV41CudaGraphs,
    pub kv_cache_layout: KvCacheLayout,
    pub gpus: u32,
    pub speculation: Option<Speculation>,
    /// Target and draft graph sizes for DeepInfer speculation.
    pub deepinfer_graphs: Option<(Vec<u32>, Vec<u32>)>,
}

fn vllm_layout(deep_select: bool, serialize_streams: bool) -> EngineLayout {
    EngineLayout::Vllm(VllmLayout {
        padded_heads: vllm::PADDED_HEADS,
        swa_page_rows: kv_layout::SWA_BLOCK_SIZE,
        kv_block_size: kv_layout::KV_BLOCK_SIZE,
        ratio1_index_page_keys: vllm::RATIO1_INDEX_PAGE_FALLBACK,
        prefill_chunk_size: vllm::PREFILL_CHUNK_SIZE,
        deep_select,
        serialize_streams,
    })
}

impl Deployment {
    /// Math constants that only appear in the recording. The draft has its own config, so its constants are not set here.
    pub fn with_constants(mut self, constants: ConfigConstants) -> Self {
        self.geometry.constants = constants;
        self
    }

    /// vLLM: TP attention + EP experts on the same GPUs. Aligned to the 2026-09-24 capture, whose vLLM (892da0822f) had no DeepSelect; the
    /// vLLM of every later capture has it.
    pub fn tensor_parallel(model: &DeepseekV41ModelCfg, parallel: &DeepseekV41VllmParallel, demand: &ExpertDemand) -> Result<Self, BuildError> {
        // Whether it can be deployed, the graphs, the replay rule and the KV layout are engine rules.
        let engine = vllm::engine_rules(model, parallel, demand)?;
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
                engine: vllm_layout(false, parallel.serialize_streams),
            },
            gpu_name: parallel.gpu_name.clone(),
            data_parallel: None,
            moe: MoeExchange::TensorParallel { expert_ranks: parallel.ep_size, demand: demand.clone() },
            engram_table_rows: Some(vllm::ENGRAM_TABLE_ROWS_RANK0),
            engram_consumed: true,
            replay: engine.replay,
            graphs: engine.graphs,
            kv_cache_layout: engine.kv_cache_layout,
            gpus: parallel.tp_size,
            speculation: None,
            deepinfer_graphs: None,
        })
    }

    /// One PP stage: one GPU, nothing sharded. [`pipeline`](super::pipeline) gives each stage's replay rule and KV layout.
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
                engine: if parallel.deepinfer.is_some() { deepinfer_layout(model, 1) } else { vllm_layout(true, false) },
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

    /// DP attention + EP experts, with vLLM or DeepInfer kernels.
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
                    None => vllm_layout(true, false),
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

    /// vLLM TP + DSpark. demand is the target's routing counted at the verify width; draft_demand is for the draft's experts.
    pub fn tensor_parallel_dspark(model: &DeepseekV41ModelCfg, parallel: &DeepseekV41VllmParallel, demand: &ExpertDemand, dspark: &DsparkCfg, draft_demand: &ExpertDemand,
        draft_tokens: u32) -> Result<Self, BuildError> {
        let mut deployment = Self::tensor_parallel(model, parallel, demand)?;
        deployment.geometry.engine = vllm_layout(true, parallel.serialize_streams);
        dspark::check_draft(dspark, draft_demand, draft_tokens)?;
        deployment.graphs = DeepseekV41CudaGraphs::new(&parallel.cudagraph_capture_sizes, parallel.max_num_seqs, &[draft_tokens + 1]);
        deployment.kv_cache_layout = kv_layout::kv_cache_layout(model, parallel.tp_size, dspark.num_draft_layers);
        let draft = Geometry { model: draft_model(model, dspark), ..deployment.geometry.clone() };
        let moe = MoeExchange::TensorParallel { expert_ranks: parallel.ep_size, demand: draft_demand.clone() };
        deployment.speculation = Some(speculation(model, dspark, draft_tokens, draft, moe, None));
        Ok(deployment)
    }

    /// DP + DSpark (vLLM), or DP + DFlash (DeepInfer, which needs dflash).
    #[allow(clippy::too_many_arguments)]
    pub fn data_parallel_dspark(model: &DeepseekV41ModelCfg, parallel: &DeepseekV41VllmDpParallel, demand: &ExpertDemand, fetch: EngramFetch, dspark: &DsparkCfg,
        draft_demand: &ExpertDemand, draft_tokens: u32, proposer: DpSpeculation) -> Result<Self, BuildError> {
        let mut deployment = Self::data_parallel(model, parallel, demand, fetch)?;
        let dflash = match proposer {
            DpSpeculation::Dflash(options) => Some(options),
            _ => None,
        };
        let rules = deepinfer_dflash::draft_rules(dspark, parallel, draft_demand, draft_tokens, dflash)?;
        if rules.is_none() {
            // DeepInfer's own layout already holds every MTP layer's window.
            deployment.kv_cache_layout = kv_layout::kv_cache_layout(model, 1, dspark.num_draft_layers);
        }
        let graphs = DeepseekV41CudaGraphs::new(&parallel.cudagraph_capture_sizes, parallel.max_num_seqs, &[draft_tokens + 1]);
        let ranks = parallel.dp_size;
        let draft_cfg = draft_model(model, dspark);
        let mut draft = Geometry { model: draft_cfg.clone(), ..deployment.geometry.clone() };
        let (moe, sampler) = match (&parallel.deepinfer, dflash, rules) {
            (Some(deepinfer), Some(dflash), Some(rules)) => {
                // A target decode request is the whole verify width of rows; the draft still has one row per request.
                deployment.geometry.engine = deepinfer_layout(model, draft_tokens + 1);
                draft.max_rank_rows = parallel.max_num_batched_tokens.max(*rules.target_graph_sizes.last().expect("graph sizes are not empty"));
                deployment.deepinfer_graphs = Some((rules.target_graph_sizes, rules.draft_graph_sizes));
                // The draft never forces balance: every row follows the real routing, and EPLB places the redundant experts.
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
                let moe = if let DpSpeculation::DsparkMegaMoe { target_redundant, draft_redundant, prefill_chunk_tokens } = proposer {
                    let target = if prefill_chunk_tokens > 0 { demand.with_group_size(prefill_chunk_tokens) } else { demand.clone() };
                    deployment.moe = vllm_mega_moe(&deployment.geometry, ranks, target, target_redundant, "target")?;
                    vllm_mega_moe(&draft, ranks, draft_demand.clone(), draft_redundant, "draft")?
                } else {
                    let group = ExpertParallelGroup::new(ranks, Fabric::Nvlink, draft.max_rank_rows * ranks);
                    MoeExchange::AllGather { group, demand: draft_demand.clone() }
                };
                (moe, None)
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

    /// Each layer's kind. Schedules DeepInfer builds once per step go to the first layer that uses them.
    fn layer_kinds(&self, layers: Range<u32>) -> Vec<LayerKind> {
        let mut kinds: Vec<(u32, LayerKind)> = layers.map(|layer| (layer, self.geometry.model.layer_kind(layer))).collect();
        if self.is_deepinfer() {
            mark_deepinfer_schedules(&mut kinds);
        }
        kinds.into_iter().map(|(_, kind)| kind).collect()
    }

    /// Sets backends only for calls the recording has (a PP stage may have no indexer or no head).
    pub fn backend_defaults(&self, recording: &Recording) -> BackendDefaults {
        let call = |defaults: BackendDefaults, name: &'static str, backends: &'static [&'static str]| {
            if recording.calls.iter().any(|call| call.name == name) { defaults.call(name, backends) } else { defaults }
        };
        let defaults = BackendDefaults::new()
            .kind::<ElementwiseSpec>(vllm::ELEMENTWISE_BACKENDS)
            .kind::<GemmFp32OutputSpec>(vllm::FP32_GEMM_BACKENDS)
            .kind::<EngramLookupSpec>(vllm::ENGRAM_LOOKUP_BACKENDS)
            .kind::<AllReduceFusionSpec>(vllm::ALL_REDUCE_BACKENDS)
            .kind::<AllReduceSpec>(vllm::ALL_GATHER_PROXY_BACKENDS)
            .kind::<Nvfp4FusedMoeSpec>(vllm::MOE_BACKENDS)
            .kind::<MoeEpQuantizedAllGatherSpec>(data_parallel::COLLECTIVE_BACKENDS)
            .kind::<MoeEpReduceScatterSpec>(data_parallel::COLLECTIVE_BACKENDS)
            .kind::<MegaGateSpec>(data_parallel::MEGA_GATE_BACKENDS)
            .kind::<MegaMoeSpec>(data_parallel::MEGA_MOE_BACKENDS);
        let Some(layout) = self.geometry.vllm() else {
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
                .kind::<CompressedSparseMlaRopeCastSpec>(data_parallel::DEEPINFER_DECODE_ATTN_BACKENDS);
        };
        let defaults = defaults
            .kind_with_dtype::<SingleGemmSpec>(DType::Mxfp8E4m3, vllm::MXFP8_GEMM_BACKENDS)
            .kind_with_dtype::<SingleGemmSpec>(DType::Bf16, vllm::LM_HEAD_BACKENDS)
            .kind::<BatchedGemmSpec>(vllm::WO_A_BACKENDS)
            .kind::<MhcFusedPostPreRmsNormSpec>(vllm::MHC_BACKENDS)
            .kind::<MhcPreRmsNormSpec>(vllm::MHC_TILELANG_BACKENDS)
            .kind::<MhcPostSpec>(vllm::MHC_TILELANG_BACKENDS)
            .kind::<QPadKvRopeMxfp8InsertSpec>(vllm::KV_INSERT_BACKENDS)
            .kind::<DsaMqaLogitsPrefillSpec>(vllm::INDEX_LOGITS_BACKENDS)
            .kind::<DsaPagedMqaLogitsDecodeSpec>(vllm::INDEX_LOGITS_BACKENDS)
            .kind::<DsaTopkPrefillSpec>(vllm::INDEX_TOPK_BACKENDS)
            .kind::<SparseIndexerTopkSpec>(vllm::INDEX_TOPK_BACKENDS)
            .kind::<CandidateBlockTopkSpec>(if layout.deep_select { vllm::CANDIDATE_DEEP_SELECT_BACKENDS } else { vllm::CANDIDATE_TORCH_TOPK_BACKENDS })
            .kind::<CandidateBlockMaskSpec>(vllm::CANDIDATE_MASK_BACKENDS)
            .kind::<CompressedSparseMlaRopeCastSpec>(vllm::MEGA_ATTN_BACKENDS);
        // The kernel before the first three has already quantized their input, so these GEMMs do not quantize.
        [
            ("attn.wq_b", vllm::MXFP8_PREQUANTIZED_GEMM_BACKENDS),
            ("attn.indexer.wq_b", vllm::MXFP8_PREQUANTIZED_GEMM_BACKENDS),
            ("attn.wo_b", vllm::MXFP8_PREQUANTIZED_GEMM_BACKENDS),
            ("attn.decode_swapab", vllm::SWAPAB_ATTN_BACKENDS),
        ].into_iter().fold(defaults, |defaults, (name, backends)| call(defaults, name, backends))
    }
}

fn speculation(model: &DeepseekV41ModelCfg, dspark: &DsparkCfg, draft_tokens: u32, geometry: Geometry, moe: MoeExchange, deepinfer_sampler: Option<DeepInferSampler>) -> Speculation {
    let kv = kv_layout::kv_groups(model, dspark.num_draft_layers);
    Speculation { dspark: dspark.clone(), draft_tokens, geometry, moe, kv_groups: DraftGroups { kv, draft_kv: dspark.num_draft_layers.min(kv.swa) }, deepinfer_sampler }
}

pub fn deepinfer_layout(model: &DeepseekV41ModelCfg, decode_rows_per_request: u32) -> EngineLayout {
    EngineLayout::DeepInfer(DeepInferLayout {
        kv_page_tokens: data_parallel::DEEPINFER_BLOCK_SIZE,
        swa_ring_rows: model.sliding_window + data_parallel::DEEPINFER_BACKTRACKING_TOKENS,
        decode_rows_per_request,
    })
}

/// DeepInfer's expert group: routing is drawn in runs of a prefill chunk; the imbalance is measured on all layers' distributions.
pub fn mega_moe_group(model: &DeepseekV41ModelCfg, engine: &DeepInferEngine, demand: &ExpertDemand, ranks: u32, max_rank_rows: u32) -> ExpertGroup {
    let demand = engine.prefill_chunk_tokens.map_or_else(|| demand.clone(), |chunk| demand.with_group_size(chunk));
    let num_redundant = engine.num_redundant_experts;
    let placement = if engine.force_load_balance { SlotPlacement::ForcedBalance { num_redundant } } else { SlotPlacement::Eplb { num_redundant } };
    expert_group(model, ranks, max_rank_rows, demand, placement)
}

fn vllm_mega_moe(geometry: &Geometry, ranks: u32, demand: ExpertDemand, num_redundant: u32, role: &str) -> Result<MoeExchange, BuildError> {
    let model = &geometry.model;
    let slots = model.num_experts.checked_add(num_redundant).ok_or_else(|| data_parallel::fit_failed(format!("{role} expert slots overflow u32")))?;
    if slots % ranks != 0 {
        return Err(data_parallel::fit_failed(format!("{slots} {role} expert slots must split over {ranks} EP ranks")));
    }
    // A single marginal stands for every draft layer.
    for layer in 0..model.num_layers {
        demand.layer(layer as usize).map_err(|err| data_parallel::fit_failed(format!("{role} MegaMoE demand: {err:#}")))?;
    }
    let placement = if num_redundant == 0 { SlotPlacement::Contiguous } else { SlotPlacement::Eplb { num_redundant } };
    Ok(MoeExchange::MegaMoe(expert_group(model, ranks, geometry.max_rank_rows, demand, placement)))
}

fn expert_group(model: &DeepseekV41ModelCfg, ranks: u32, max_rank_rows: u32, demand: ExpertDemand, placement: SlotPlacement) -> ExpertGroup {
    ExpertGroup {
        swiglu_limit: None,
        rank_count: ranks,
        num_experts: model.num_experts,
        experts_per_token: model.top_k,
        intermediate: Dim::param("moe_intermediate", model.moe_intermediate_size),
        scoring: "sqrtsoftplus".into(),
        skew_demand: Some(demand.clone()),
        demand,
        placement,
        max_rows_per_rank: max_rank_rows,
    }
}

// ───────────────────────── Model ─────────────────────────

pub(super) struct DecoderLayer {
    engram: Option<EngramBlock>,
    pub attention: AttentionBlock,
    ffn: MoeBlock,
}

/// What one rank carries when it reaches a layer.
#[derive(Clone)]
pub(super) struct RankState {
    pub stream: ResidualStream,
    /// Engram entries not used yet: (layer, entries).
    pub engram: Vec<(u32, Tensor)>,
}

/// The layers of one program: the whole model, or the segments of one PP stage.
pub struct DeepseekV41 {
    pub(super) deployment: Deployment,
    pub(super) layers: BTreeMap<usize, DecoderLayer>,
    /// Only in the program with the first layer.
    embedding: Option<Tensor>,
    /// Only in the program with the last layer.
    head: Option<HeadWeights>,
    proposer: Option<Proposer>,
}

struct HeadWeights {
    final_norm: Tensor,
    lm_head: Tensor,
}

/// What the head reads: the merged hc streams and the mix that collapses them.
#[derive(Stash)]
struct HeadInputs {
    streams: Tensor,
    pre: Tensor,
}

impl DeepseekV41 {
    pub fn new(deployment: Deployment) -> Self {
        let layers = 0..deployment.geometry.model.num_layers;
        Self::with_segments(deployment, &[layers])
    }

    /// Only these segments. Each is a forward of its own, so DeepInfer's once-per-step schedules are built once in each.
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

    /// Runs region for every DP rank on its own batch; with one group of requests, on the current batch.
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

    /// The first layer, after embedding and n-gram hash. The Engram lookup shares its GPU, so it runs serially, before the exchange.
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

    /// A later layer. For the cut layer, cut is its attention: it first writes KV at the split and gathers the rows to keep.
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

    /// The draft's KV is projected from the residual streams after the chosen layers.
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

    /// N-gram hash: one int64 ID per head, held as two 4-byte values. Each row reads its own token and the few before it.
    pub(super) fn engram_hash(&self) -> Tensor {
        let geometry = &self.deployment.geometry;
        let model = &geometry.model;
        // Prepared before the model runs (by DeepInfer's gather_engram_tokens; speculative deployments record it in plumbing).
        let window = dsl::input_port("prologue.ngram_window", geometry.row(model.engram_lookback_depth + 1), DType::Fp32, false);
        op::row_stream("prologue.engram_hash", ROWS, &[window], &[("ids", vec![Dim::lit(2 * model.engram_hash_heads)], DType::Fp32)])[0]
    }

    /// Under TP the vocabulary is split: each rank looks up its own part, then they are summed.
    pub(super) fn embed(&self, prefix: &str, token_ids: Tensor) -> Tensor {
        let geometry = &self.deployment.geometry;
        let output = [("output", vec![geometry.hidden.clone()], DType::Bf16)];
        let embedded = op::row_stream(&format!("{prefix}.embedding"), ROWS, &[token_ids, self.embedding.expect("only the program with the first layer has the embedding")], &output)[0];
        geometry.all_reduce(&format!("{prefix}.embedding_all_reduce"), embedded)
    }

    /// Entries for the Engram layers of this program.
    pub(super) fn engram_entries(&self, hash_ids: Tensor) -> Vec<(u32, Tensor)> {
        let geometry = &self.deployment.geometry;
        geometry.model.engram_layer_ids.iter().filter(|&&layer| self.layers.contains_key(&(layer as usize))).map(|&layer| (layer, match self.deployment.engram_table_rows {
            Some(table_rows) => dsl::in_layer(layer as usize, || engram::lookup(layer, geometry, hash_ids, table_rows)),
            None => engram::fetch_not_priced(layer, geometry, hash_ids, self.deployment.engram_consumed),
        })).collect()
    }

    /// The part of a layer each rank runs alone: Engram, attention, and the FFN up to the exchange (under TP the whole FFN).
    fn before_exchange(&self, layer: usize, state: &mut RankState, is_cut: bool) -> Option<RankLocal> {
        let block = &self.layers[&layer];
        let after_engram = block.engram.as_ref().map(|engram| {
            let entries = state.engram.iter().find(|(owner, _)| *owner as usize == layer).expect("the first layer looks up the Engram layers' entries").1;
            engram.forward(&self.deployment.geometry, &mut state.stream, entries)
        });
        sublayers(&block.attention, &block.ffn, &mut state.stream, after_engram, is_cut)
    }

    /// The replay split: the cut layer writes KV for all rows before the cut, then gathers each request's kept rows. No split, no work.
    pub(super) fn cut(&self, attention: &AttentionBlock, stream: ResidualStream) -> ResidualStream {
        let geometry = &self.deployment.geometry;
        let runs = BatchPredicate::flag(RUNS);
        let splits = BatchPredicate::flag(SPLITS_AT_CUT);
        let kept = dsl::if_else(&splits, "replay", || {
            dsl::on_batch(EVERY_ROW, || dsl::when(&runs, || attention.write_kv(stream)));
            // Each row also carries an int64 position and an int32 token ID.
            let position_and_id = dsl::input_port("replay.position_and_id", geometry.row(3), DType::Fp32, false);
            // Each request keeps its last window rows, which are not contiguous among the rows before the cut.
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
            let gathered = dsl::when(&runs, || op::row_stream("replay.gather", ROWS, &moved, &outputs));
            geometry.define_mix_parts(gathered[2]);
            // The cut layer selects its own index, so the kept rows do not need the one from before the cut.
            ResidualStream { pending: gathered[0], streams: gathered[1], mixes: gathered[2], selected_index: None }
        }, || ResidualStream { selected_index: None, ..stream });
        geometry.define_mix_parts(kept.mixes);
        kept
    }

    /// Writes back the last FFN, merges the hc streams, then norm and lm_head; replayed rows are first scattered into the whole batch.
    /// draft_sources are the residual streams after the layers the draft reads.
    pub(super) fn head(&self, last: ResidualStream, draft_sources: &[Tensor]) -> Tensor {
        let geometry = &self.deployment.geometry;
        // The rows the last layer ran: those kept after the cut under replay, otherwise all rows.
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
                // The layers the draft reads are all after the cut: scatter their merged hidden too, one row per layer.
                let row = vec![Dim::lit(speculation.dspark.target_layer_ids.len() as u32), geometry.hidden.clone()];
                let shape = std::iter::once(Extent::BatchRows(ROWS)).chain(row.iter().cloned().map(Extent::Fixed)).collect();
                moved.push(dsl::omitted_writer("replay.draft_hidden", draft_sources, shape, DType::Bf16,
                    "each of these layers averages its residual paths on the rows that ran, before they are scattered; the averaging is priced later, on the draft's rows"));
                outputs.push(("draft_hidden", row, DType::Bf16));
            }
            HeadInputs { streams, pre: joined_pre } = dsl::if_else(&scatters, "head.joined", || {
                let scattered = op::row_stream("replay.scatter", ROWS, &moved, &outputs);
                HeadInputs { streams: scattered[0], pre: scattered[1] }
            }, || HeadInputs { streams: dsl::view_with_rows(streams, ROWS, "head.streams"), pre: dsl::view_with_rows(pre, ROWS, "head.kept_pre") });
        }
        self.logits("head", streams, joined_pre)
    }

    /// The draft uses the same head and needs logits for every row.
    pub(super) fn draft_head(&self, last: ResidualStream) -> Tensor {
        let streams = self.deployment.geometry.standalone_post("draft.head.mhc_post", HEAD_POST_ROWS, &last);
        self.logits("draft.head", streams, dsl::part(last.mixes, "pre"))
    }

    fn logits(&self, prefix: &str, streams: Tensor, pre: Tensor) -> Tensor {
        let geometry = &self.deployment.geometry;
        let weights = self.head.as_ref().expect("only the program with the last layer has the head");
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

/// The part of a layer each rank runs alone: attention, and the FFN up to the exchange (under TP the whole FFN).
pub(super) fn sublayers(attention: &AttentionBlock, ffn: &MoeBlock, stream: &mut ResidualStream, after_engram: Option<SublayerInput>, is_cut: bool) -> Option<RankLocal> {
    attention.forward(stream, after_engram, is_cut);
    if ffn.is_rank_local() {
        ffn.forward(stream);
        return None;
    }
    Some(ffn.rank_local(stream))
}

/// The part across ranks (none under TP).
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

// ───────────────────────── Compile and evaluate ─────────────────────────

/// DeepSeek-V4.1 without speculation.
pub struct DeepseekV41Model {
    pub deployment: Deployment,
    rules: BatchRules,
    pub compiled: CompiledProgram,
}

impl DeepseekV41Model {
    pub fn build(name: &str, deployment: Deployment, bridge: &PerfApiBridge) -> Result<Self, BuildError> {
        let recording = dsl::record(&deployment.gpu_name, || {
            dsl::provide_row_counts(crate::rules::batch::PROVIDED_ROW_COUNTS);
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

/// DeepSeek-V4.1 with speculative decoding (DSpark or DFlash).
pub struct DeepseekV41SpeculativeModel {
    pub deployment: Deployment,
    rules: BatchRules,
    pub compiled: CompiledProgram,
}

impl DeepseekV41SpeculativeModel {
    pub fn build(name: &str, deployment: Deployment, bridge: &PerfApiBridge) -> Result<Self, BuildError> {
        assert!(deployment.speculation.is_some(), "the deployment has no speculation");
        let DeepseekV41Model { deployment, rules, compiled } = DeepseekV41Model::build(name, deployment, bridge)?;
        Ok(DeepseekV41SpeculativeModel { deployment, rules, compiled })
    }

    pub fn rules(&self) -> &BatchRules {
        &self.rules
    }

    pub(super) fn valid_batch(&self, input: &SpeculativeArchInput) -> language::batch::IterationBatch {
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
