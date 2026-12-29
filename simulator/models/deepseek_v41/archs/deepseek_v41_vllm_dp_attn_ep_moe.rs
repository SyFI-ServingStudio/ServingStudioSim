//! `type: deepseek_v41_vllm_dp_attn_ep_moe`

use anyhow::{Context, Result};
use model_shared::routing::ExpertDemandSource;
use model_shared::spec::{ArchParams, ModelSpec, RoutingKind, BUILD_CONTEXT, ROUTING_KINDS};
use kernel::PerfApiBridge;
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::{
    constants, deepinfer_engine, model_cfg, DeepseekV41Engine, ENGINES, default_decoder_swa_bounded_replay,
    default_deepinfer_max_num_seqs, default_deepseek_v41_cudagraph_capture_sizes, default_deepseek_v41_max_num_batched_tokens,
};
use crate::programs::whole_model::{DeepseekV41Model, Deployment};
use crate::rules::data_parallel::DeepseekV41VllmDpParallel;
use crate::rules::engram_fetch::{EngramFetch, ENGRAM_FETCH_CHOICES};
use crate::rules::vllm::resolve_max_model_len;

const fn default_deepseek_v41_dp_size() -> u32 {
    4
}

/// DeepSeek-V4.1-Flash under vLLM DP4 attention + EP4 experts on B200
/// (`--data-parallel-size 4 --enable-expert-parallel`, TP1): every rank
/// its own engine with its own batch and KV; attention, Engram, shared
/// expert and the full-vocabulary lm_head at TP1, the routed experts
/// behind an MXFP8 all-gatherv and a bf16 reduce-scatterv.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct DeepseekV41VllmDpAttnEpMoe {
    #[serde(flatten)]
    pub model: ModelSpec,
    /// Which experts tokens go to: `uniform` (synthetic, even load), `random` (synthetic, skewed by `routing_seed`),
    /// `popularity` (measured loads, `expert_popularity_file`) or `corpus` (recorded routes, `token_corpus_file`).
    #[param(string, choices = ROUTING_KINDS, cache_key)]
    pub routing: RoutingKind,
    #[serde(default)]
    #[param(cache_key)]
    pub routing_seed: Option<u64>,
    #[serde(default)]
    #[param(cache_key)]
    pub expert_popularity_file: Option<String>,
    /// Recorded per-token expert routes from a `token_corpus` pass, as a
    /// manifest path. Requires `routing = corpus`.
    #[serde(default)]
    #[param(cache_key)]
    pub token_corpus_file: Option<String>,
    /// vLLM `--max-model-len`, as for `deepseek_v41_vllm`.
    #[serde(default)]
    #[param(cache_key)]
    pub max_model_len: Option<u32>,
    /// vLLM's decoder SWA bounded replay, as for `deepseek_v41_vllm`;
    /// the DP ranks replay together.
    #[serde(default = "default_decoder_swa_bounded_replay")]
    #[param(default = true, cache_key)]
    pub decoder_swa_bounded_replay: bool,
    /// vLLM `--max-num-batched-tokens` per rank, as for `deepseek_v41_vllm`.
    #[serde(default = "default_deepseek_v41_max_num_batched_tokens")]
    #[param(default = 2048, cache_key)]
    pub max_num_batched_tokens: u32,
    /// vLLM `--cudagraph-capture-sizes` per rank, as for
    /// `deepseek_v41_vllm`. Omitted: vLLM's default list up to 2048.
    /// Empty: eager.
    #[serde(default = "default_deepseek_v41_cudagraph_capture_sizes")]
    pub cudagraph_capture_sizes: Vec<u32>,
    /// Serving engine whose kernels run the layers: `vllm` (the fork) or
    /// `deepinfer` (DeepGEMM mega MoE, DeepGEMM MXFP8 linears, YoCo
    /// prefill truncation; `DeepInferEngine`).
    #[serde(default)]
    #[param(string, default = "vllm", choices = ENGINES, cache_key)]
    pub engine: DeepseekV41Engine,
    /// DeepInfer only: EPLB redundant expert slots (`num_extra_experts`).
    #[serde(default)]
    #[param(default = 0, cache_key)]
    pub num_redundant_experts: u32,
    /// DeepInfer only: YoCo prefill truncation keeps this many rows per
    /// request past the cut layer (`DEEPINFER_YOCO_PREFILL_KEEP_TOKENS`);
    /// 0 = off. `decoder_swa_bounded_replay` is vLLM's and is ignored.
    #[serde(default)]
    #[param(default = 0, cache_key)]
    pub yoco_keep_tokens: u32,
    /// How Engram rows reach the GPU: `uva` (vLLM's host-UVA lookup; under
    /// `engine: deepinfer` an approximation), `off` (the fetch priced out,
    /// the Engram blocks' compute stays) or `none` (Engram fully off).
    /// `true`/`false` read as uva/off.
    #[serde(default)]
    #[param(string, default = "uva", choices = ENGRAM_FETCH_CHOICES, cache_key)]
    pub engram_fetch: EngramFetch,
    /// DeepInfer only: `max_num_seqs` (EngineArgs default 256). It sizes
    /// the per-sequence state slots DeepInfer reserves out of the KV budget
    /// (`cache_engine.py`), so it moves the token capacity.
    #[serde(default = "default_deepinfer_max_num_seqs")]
    #[param(default = 256, cache_key)]
    pub deepinfer_max_num_seqs: u32,
    /// DP ranks per replica, which are also its EP group (2, 4 or 8; the
    /// captured deployment is 4). A pool of `replicas` such groups places
    /// sessions by prefix affinity like the PP replicas.
    #[serde(default = "default_deepseek_v41_dp_size")]
    #[param(default = 4, cache_key)]
    pub dp_size: u32,
    /// DeepInfer only: its benchmark's `DEEPINFER_FORCE_LOAD_BALANCE=1`
    /// (`examples/benchmark.py`): every token takes top-k distinct slots
    /// uniformly at random instead of the router's experts. For
    /// reproducing DeepInfer's own benchmark numbers only.
    #[serde(default)]
    #[param(default = false, cache_key)]
    pub force_load_balance: bool,
    /// DeepInfer only, `routing: corpus`: the tokens one request
    /// contributes to a prefill batch (its prompt chunk). The mega MoE
    /// draws a batch's routes as contiguous corpus segments of this
    /// length, because one request's tokens route alike; 0 draws
    /// independent tokens.
    #[serde(default)]
    #[param(default = 0, cache_key)]
    pub prefill_chunk_tokens: u32,
}

impl DeepseekV41VllmDpAttnEpMoe {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<DeepseekV41Model> {
        let model = model_cfg(&self.model)?;
        let parallel = DeepseekV41VllmDpParallel {
            gpu_name: gpu.to_string(),
            max_model_len: resolve_max_model_len(self.max_model_len, model.max_position_embeddings)?,
            decoder_swa_bounded_replay: self.decoder_swa_bounded_replay,
            max_num_batched_tokens: self.max_num_batched_tokens,
            cudagraph_capture_sizes: self.cudagraph_capture_sizes.clone(),
            deepinfer: deepinfer_engine(
                self.engine,
                self.num_redundant_experts,
                self.yoco_keep_tokens,
                self.engram_fetch,
                self.force_load_balance,
                self.prefill_chunk_tokens,
                self.deepinfer_max_num_seqs,
            )?,
            dp_size: self.dp_size,
        };
        let source = ExpertDemandSource {
            kind: self.routing,
            seed: self.routing_seed,
            num_experts: model.num_experts,
            experts_per_token: model.top_k,
            ep_size: self.dp_size as u16,
            expert_popularity_file: self.expert_popularity_file.as_deref(),
            token_corpus_file: self.token_corpus_file.as_deref(),
            num_routed_layers: model.num_layers,
        };
        // One binding over all routed layers; one row per decode request.
        let demand = source.demand(0..model.num_layers as usize, 1)?;
        let deployment = Deployment::data_parallel(&model, &parallel, &demand, self.engram_fetch)?.with_constants(constants(&self.model)?);
        DeepseekV41Model::build(&name, deployment, bridge).context(BUILD_CONTEXT)
    }
}

impl ArchParams for DeepseekV41VllmDpAttnEpMoe {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        resolve_max_model_len(self.max_model_len, self.model.max_position_embeddings()?)
    }
}
