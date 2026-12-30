//! `type: deepseek_v41_vllm_dp_attn_ep_moe_dspark`

use anyhow::{ensure, Context, Result};
use model_shared::routing::ExpertDemandSource;
use model_shared::spec::{refuse_unread, ArchParams, ModelSpec, RoutingKind, BUILD_CONTEXT, ROUTING_KINDS};
use kernel::PerfApiBridge;
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::{
    constants, deepinfer_engine, DEEPINFER_ONLY, dspark_draft, model_cfg, DeepseekV41Engine, ENGINES, vllm_bounded_replay,
    default_dspark_draft_tokens,
};
use crate::programs::whole_model::{DeepseekV41SpeculativeModel, Deployment, DpSpeculation};
use crate::rules::data_parallel::{DeepInferEngine, DeepseekV41VllmDpParallel, DP_SIZE};
use crate::rules::deepinfer_dflash::{DeepInferSampling, DflashDeepInfer};
use crate::rules::engram_fetch::{EngramFetch, ENGRAM_FETCH_CHOICES};
use crate::rules::vllm::resolve_max_model_len;

/// DeepInfer's default for both CUDA graph intervals.
const DEEPINFER_GRAPH_INTERVAL: u32 = 8;

const MOE_BACKENDS: [&str; 2] = ["flashinfer_trtllm", "deep_gemm_mega_moe"];

/// vLLM's `--kernel-config` MoE backend, used by both target and proposer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MoeBackend {
    #[default]
    FlashinferTrtllm,
    DeepGemmMegaMoe,
}

/// [`DeepseekV41VllmDspark`](super::DeepseekV41VllmDspark) over the DP4 target
/// (`deepseek_v41_vllm_dp_attn_ep_moe`): rank-local sampler and proposer
/// edges, draft layers as DP layers with the EP-sharded draft MoE.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct DeepseekV41VllmDpAttnEpMoeDspark {
    #[serde(flatten)]
    pub model: ModelSpec,
    /// Which experts tokens go to: `uniform` (synthetic, even load), `random` (synthetic, skewed by `routing_seed`),
    /// `popularity` (measured loads, `expert_popularity_file`) or `corpus` (recorded routes, `token_corpus_file`).
    /// This is the target's; the draft MoE routes uniformly (no capture).
    #[param(string, choices = ROUTING_KINDS, cache_key)]
    pub routing: RoutingKind,
    #[serde(default)]
    #[param(cache_key)]
    pub routing_seed: Option<u64>,
    #[serde(default)]
    #[param(cache_key)]
    pub expert_popularity_file: Option<String>,
    /// Target per-token routes (`routing = corpus`), recorded at the
    /// verify width when available.
    #[serde(default)]
    #[param(cache_key)]
    pub token_corpus_file: Option<String>,
    /// vLLM `--max-model-len`, as for `deepseek_v41_vllm`.
    #[serde(default)]
    #[param(cache_key)]
    pub max_model_len: Option<u32>,
    /// Positions drafted per request: must equal `dspark_block_size`.
    #[serde(default = "default_dspark_draft_tokens")]
    #[param(default = 5, cache_key)]
    pub draft_tokens: u32,
    /// Decoder SWA bounded replay of the target, as for `deepseek_v41_vllm`.
    /// vLLM only; default true.
    #[serde(default)]
    #[param(cache_key)]
    pub decoder_swa_bounded_replay: Option<bool>,
    /// vLLM `--max-num-batched-tokens`, as for `deepseek_v41_vllm`.
    #[param(cache_key)]
    pub max_num_batched_tokens: u32,
    /// The engine's `max_num_seqs`, as for `deepseek_v41_vllm`. DeepInfer's largest graphs hold `max_num_seqs x (1 + draft_tokens)`
    /// target rows and `max_num_seqs` draft requests.
    #[param(cache_key)]
    pub max_num_seqs: u32,
    /// vLLM `--cudagraph-capture-sizes`, as for `deepseek_v41_vllm`; the FULL verify and draft graphs' request counts derive from it at the
    /// verify width. `[]`: eager. DeepInfer takes only `[]` and sizes its graphs from `max_num_seqs` and the two graph intervals below.
    /// Required, so that leaving it out cannot choose a price.
    pub cudagraph_capture_sizes: Vec<u32>,
    /// Serving engine, as for `deepseek_v41_vllm_dp_attn_ep_moe`. Under
    /// `deepinfer` the proposer is DeepInfer's DFlash (mtp/dflash.py).
    #[serde(default)]
    #[param(string, default = "vllm", choices = ENGINES, cache_key)]
    pub engine: DeepseekV41Engine,
    /// vLLM only. DeepGEMM fuses dispatch, the routed and shared experts and combine on SM100.
    #[serde(default)]
    #[param(string, default = "flashinfer_trtllm", choices = MOE_BACKENDS, cache_key)]
    pub moe_backend: MoeBackend,
    /// vLLM MegaMoE target EPLB slots. Zero keeps contiguous expert placement.
    #[serde(default)]
    #[param(default = 0, cache_key)]
    pub mega_moe_redundant_experts: u32,
    /// vLLM MegaMoE draft EPLB slots, independent of the target.
    #[serde(default)]
    #[param(default = 0, cache_key)]
    pub mega_moe_draft_redundant_experts: u32,
    /// Draw the target's corpus routes in contiguous runs of this size. Zero keeps the original verify width.
    #[serde(default)]
    #[param(default = 0, cache_key)]
    pub mega_moe_prefill_chunk_tokens: u32,
    /// DeepInfer only: the target MoE's EPLB redundant slots.
    #[serde(default)]
    #[param(default = 0, cache_key)]
    pub num_redundant_experts: u32,
    /// DeepInfer only: the draft MoE's redundant slots
    /// (`dflash_num_extra_experts`).
    #[serde(default)]
    #[param(default = 0, cache_key)]
    pub draft_num_redundant_experts: u32,
    /// DeepInfer only: YoCo prefill truncation, as for
    /// `deepseek_v41_vllm_dp_attn_ep_moe`.
    #[serde(default)]
    #[param(default = 0, cache_key)]
    pub yoco_keep_tokens: u32,
    /// How Engram rows reach the GPU, as for `deepseek_v41_vllm_dp_attn_ep_moe`.
    #[serde(default)]
    #[param(string, default = "uva", choices = ENGRAM_FETCH_CHOICES, cache_key)]
    pub engram_fetch: EngramFetch,
    /// DeepInfer only: `DEEPINFER_CUDAGRAPH_BATCH_SIZE_INTERVAL` (default
    /// 8; DeepInfer's benchmark sets 32): the target graphs' row sizes.
    #[serde(default)]
    #[param(cache_key)]
    pub deepinfer_graph_interval: Option<u32>,
    /// DeepInfer only: `DEEPINFER_DFLASH_CUDAGRAPH_BATCH_SIZE_INTERVAL`
    /// (default 8): the draft graphs' request sizes.
    #[serde(default)]
    #[param(cache_key)]
    pub deepinfer_draft_graph_interval: Option<u32>,
    /// DeepInfer only: forced load balance on the target MoE, as for
    /// `deepseek_v41_vllm_dp_attn_ep_moe`; the draft MoE always routes.
    #[serde(default)]
    #[param(default = false, cache_key)]
    pub force_load_balance: bool,
    /// DeepInfer only: the requests sample with top-p (`top_p < 1`), which
    /// adds a radix pass to the fused sampler.
    #[serde(default)]
    #[param(default = false, cache_key)]
    pub sampler_top_p: bool,
    /// DeepInfer only: the requests sample with top-k (`top_k > 0`).
    #[serde(default)]
    #[param(default = false, cache_key)]
    pub sampler_top_k: bool,
    /// DeepInfer only: the requests' `top_logprobs` (0 = none): a sorted
    /// top-k of that width per verify row.
    #[serde(default)]
    #[param(default = 0, cache_key)]
    pub sampler_top_logprobs: u32,
}

impl DeepseekV41VllmDpAttnEpMoeDspark {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<DeepseekV41SpeculativeModel> {
        let model = model_cfg(&self.model)?;
        let (deepinfer, proposer) = self.speculation()?;
        let parallel = DeepseekV41VllmDpParallel {
            gpu_name: gpu.to_string(),
            max_model_len: resolve_max_model_len(self.max_model_len, model.max_position_embeddings)?,
            decoder_swa_bounded_replay: vllm_bounded_replay(self.engine, self.decoder_swa_bounded_replay)?,
            max_num_batched_tokens: self.max_num_batched_tokens,
            max_num_seqs: self.max_num_seqs,
            cudagraph_capture_sizes: self.cudagraph_capture_sizes.clone(),
            deepinfer,
            dp_size: DP_SIZE,
        };
        let (dspark, draft_demand) = dspark_draft(&self.model, DP_SIZE as u16)?;
        let verify_width = self.draft_tokens.checked_add(1).context("speculative draft_tokens + 1 overflows u32")?;
        let source = ExpertDemandSource {
            kind: self.routing,
            seed: self.routing_seed,
            num_experts: model.num_experts,
            experts_per_token: model.top_k,
            ep_size: DP_SIZE as u16,
            expert_popularity_file: self.expert_popularity_file.as_deref(),
            token_corpus_file: self.token_corpus_file.as_deref(),
            num_routed_layers: model.num_layers,
        };
        // The target verifies the drafted tokens plus the one they extend.
        let demand = source.demand(0..model.num_layers as usize, verify_width)?;
        let deployment =
            Deployment::data_parallel_dspark(&model, &parallel, &demand, self.engram_fetch, &dspark, &draft_demand, self.draft_tokens, proposer)?;
        DeepseekV41SpeculativeModel::build(&name, deployment.with_constants(constants(&self.model)?), bridge).context(BUILD_CONTEXT)
    }

    fn speculation(&self) -> Result<(Option<DeepInferEngine>, DpSpeculation)> {
        let deepinfer = self.deepinfer()?;
        if self.moe_backend == MoeBackend::DeepGemmMegaMoe {
            ensure!(deepinfer.is_none(), "moe_backend is a vLLM option, DeepInfer already runs MegaMoE");
            ensure!(
                self.mega_moe_prefill_chunk_tokens == 0 || self.routing == RoutingKind::Corpus,
                "mega_moe_prefill_chunk_tokens requires routing: corpus"
            );
            return Ok((
                None,
                DpSpeculation::DsparkMegaMoe {
                    target_redundant: self.mega_moe_redundant_experts,
                    draft_redundant: self.mega_moe_draft_redundant_experts,
                    prefill_chunk_tokens: self.mega_moe_prefill_chunk_tokens,
                },
            ));
        }
        refuse_unread(
            "set moe_backend: deep_gemm_mega_moe under vLLM",
            &[
                ("mega_moe_redundant_experts", self.mega_moe_redundant_experts != 0),
                ("mega_moe_draft_redundant_experts", self.mega_moe_draft_redundant_experts != 0),
                ("mega_moe_prefill_chunk_tokens", self.mega_moe_prefill_chunk_tokens != 0),
            ],
        )?;
        Ok(match deepinfer {
            Some((engine, dflash)) => (Some(engine), DpSpeculation::Dflash(dflash)),
            None => (None, DpSpeculation::Dspark),
        })
    }

    /// The DeepInfer options of the target and of the proposer, `None` under vLLM; DeepInfer-only fields set under vLLM are an error.
    fn deepinfer(&self) -> Result<Option<(DeepInferEngine, DflashDeepInfer)>> {
        let sampling = DeepInferSampling {
            top_p: self.sampler_top_p,
            top_k: self.sampler_top_k,
            top_logprobs: self.sampler_top_logprobs,
        };
        match self.engine {
            DeepseekV41Engine::Vllm => refuse_unread(
                DEEPINFER_ONLY,
                &[
                    ("draft_num_redundant_experts", self.draft_num_redundant_experts != 0),
                    ("sampler_*", sampling != Default::default()),
                    ("deepinfer_graph_interval", self.deepinfer_graph_interval.is_some()),
                    ("deepinfer_draft_graph_interval", self.deepinfer_draft_graph_interval.is_some()),
                ],
            )?,
            DeepseekV41Engine::Deepinfer => refuse_unread(
                "DeepInfer sizes its graphs from max_num_seqs and the deepinfer_*graph_interval options",
                &[("cudagraph_capture_sizes", !self.cudagraph_capture_sizes.is_empty())],
            )?,
        }
        let graph_interval = self.deepinfer_graph_interval.unwrap_or(DEEPINFER_GRAPH_INTERVAL);
        let draft_graph_interval = self.deepinfer_draft_graph_interval.unwrap_or(DEEPINFER_GRAPH_INTERVAL);
        ensure!(graph_interval > 0 && draft_graph_interval > 0, "DeepInfer graph intervals must be positive");
        let engine = deepinfer_engine(
            self.engine,
            self.num_redundant_experts,
            self.yoco_keep_tokens,
            self.engram_fetch,
            self.force_load_balance,
            0,
            self.max_num_seqs,
        )?;
        let dflash = DflashDeepInfer {
            draft_num_redundant_experts: self.draft_num_redundant_experts,
            graph_interval,
            draft_graph_interval,
            sampling,
        };
        Ok(engine.map(|engine| (engine, dflash)))
    }
}

impl ArchParams for DeepseekV41VllmDpAttnEpMoeDspark {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        resolve_max_model_len(self.max_model_len, self.model.max_position_embeddings()?)
    }

    fn draft_tokens(&self) -> Option<u32> {
        Some(self.draft_tokens)
    }
}
