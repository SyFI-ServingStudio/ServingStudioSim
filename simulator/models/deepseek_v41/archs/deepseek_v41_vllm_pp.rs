//! `type: deepseek_v41_vllm_pp`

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
use crate::programs::pipeline::Pipeline;
use crate::rules::engram_fetch::{EngramFetch, ENGRAM_FETCH_CHOICES};
use crate::rules::pipeline::{parse_stage_layers, CutHandoff, DeepseekV41VllmPpParallel};
use crate::rules::vllm::resolve_max_model_len;

/// DeepSeek-V4.1-Flash under plain pipeline parallelism on B200: each of
/// `pp_size` stages is one GPU running a contiguous layer range at TP1 /
/// EP1 (all heads and all 384 experts local, no collective). Any partition
/// is modeled; a cut inside a KV-sharing group keeps a copy of the
/// upstream KV source on the reading stage and forwards its new entries,
/// and bounded replay spans the stages after layer 20 (see
/// [`programs::pipeline`](crate::programs::pipeline)). Runs only under deployment `pp`.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct DeepseekV41VllmPp {
    #[serde(flatten)]
    pub model: ModelSpec,
    /// Pipeline stages, one GPU each.
    #[param(cache_key)]
    pub pp_size: u16,
    /// vLLM `VLLM_PP_LAYER_PARTITION`: layers per stage, `pp_size`
    /// positive counts summing to 40. Empty: vLLM's `get_pp_indices`.
    #[serde(default)]
    pub layer_partition: Vec<u32>,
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
    /// manifest path. Requires `routing = corpus`. Routes are per token,
    /// so a corpus captured at any EP size folds to EP1.
    #[serde(default)]
    #[param(cache_key)]
    pub token_corpus_file: Option<String>,
    /// vLLM `--max-model-len`, as for `deepseek_v41_vllm`.
    #[serde(default)]
    #[param(cache_key)]
    pub max_model_len: Option<u32>,
    /// vLLM's decoder SWA bounded replay, as for `deepseek_v41_vllm`.
    #[serde(default = "default_decoder_swa_bounded_replay")]
    #[param(default = true, cache_key)]
    pub decoder_swa_bounded_replay: bool,
    /// vLLM `--max-num-batched-tokens`, as for `deepseek_v41_vllm`.
    #[serde(default = "default_deepseek_v41_max_num_batched_tokens")]
    #[param(default = 2048, cache_key)]
    pub max_num_batched_tokens: u32,
    /// vLLM `--cudagraph-capture-sizes`, as for `deepseek_v41_vllm`.
    /// Omitted: vLLM's default list up to 2048. Empty: eager.
    #[serde(default = "default_deepseek_v41_cudagraph_capture_sizes")]
    pub cudagraph_capture_sizes: Vec<u32>,
    /// Per stage, its layer ranges as `start-end` (end exclusive), stages
    /// separated by `;` (a folded split: `0-10,20-30;10-20,30-40`).
    /// Overrides `layer_partition`; a fold needs a worker back pass
    /// (`back_flush`). Empty: `layer_partition`.
    #[serde(default)]
    #[param(string, cache_key)]
    pub stage_layers: String,
    /// How the replay cut layer's input reaches it: `v1` all rows' state,
    /// `v2` continuing rows' state + collapsed hidden, `v3` continuing
    /// rows' state + the cut source's KV entries (`write_kv` before the
    /// hop).
    #[serde(default)]
    #[param(string, default = "v1", choices = ["v1", "v2", "v3"], cache_key)]
    pub cut_handoff: CutHandoff,
    /// Serving engine whose kernels run each stage, as for
    /// `deepseek_v41_vllm_dp_attn_ep_moe` (`deepinfer`: DeepGEMM mega MoE
    /// over the GPU's own 384 experts, DeepGEMM MXFP8 linears, YoCo).
    #[serde(default)]
    #[param(string, default = "vllm", choices = ENGINES, cache_key)]
    pub engine: DeepseekV41Engine,
    /// DeepInfer only: YoCo keep rows per request past the cut; 0 = off.
    #[serde(default)]
    #[param(default = 0, cache_key)]
    pub yoco_keep_tokens: u32,
    /// How Engram rows reach the GPU, as for `deepseek_v41_vllm_dp_attn_ep_moe`.
    #[serde(default)]
    #[param(string, default = "uva", choices = ENGRAM_FETCH_CHOICES, cache_key)]
    pub engram_fetch: EngramFetch,
    /// DeepInfer only: `max_num_seqs` (EngineArgs default 256). It sizes
    /// the per-sequence state slots DeepInfer reserves out of the KV budget
    /// (`cache_engine.py`), so it moves the token capacity.
    #[serde(default = "default_deepinfer_max_num_seqs")]
    #[param(default = 256, cache_key)]
    pub deepinfer_max_num_seqs: u32,
}

impl DeepseekV41VllmPp {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<Pipeline> {
        let model = model_cfg(&self.model)?;
        let parallel = DeepseekV41VllmPpParallel {
            pp_size: self.pp_size,
            layer_partition: self.layer_partition.clone(),
            gpu_name: gpu.to_string(),
            max_model_len: resolve_max_model_len(self.max_model_len, model.max_position_embeddings)?,
            decoder_swa_bounded_replay: self.decoder_swa_bounded_replay,
            max_num_batched_tokens: self.max_num_batched_tokens,
            cudagraph_capture_sizes: self.cudagraph_capture_sizes.clone(),
            stage_layers: parse_stage_layers(&self.stage_layers)?,
            cut_handoff: self.cut_handoff,
            deepinfer: deepinfer_engine(
                self.engine,
                0,
                self.yoco_keep_tokens,
                self.engram_fetch,
                false,
                0,
                self.deepinfer_max_num_seqs,
            )?,
        };
        // A stage's GPU holds every expert.
        let source = ExpertDemandSource {
            kind: self.routing,
            seed: self.routing_seed,
            num_experts: model.num_experts,
            experts_per_token: model.top_k,
            ep_size: 1,
            expert_popularity_file: self.expert_popularity_file.as_deref(),
            token_corpus_file: self.token_corpus_file.as_deref(),
            num_routed_layers: model.num_layers,
        };
        // One binding over all routed layers; one row per decode request.
        let demand = source.demand(0..model.num_layers as usize, 1)?;
        Pipeline::build(&name, &model, &parallel, &demand, &constants(&self.model)?, self.engram_fetch, bridge).context(BUILD_CONTEXT)
    }
}

impl ArchParams for DeepseekV41VllmPp {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        resolve_max_model_len(self.max_model_len, self.model.max_position_embeddings()?)
    }
}
