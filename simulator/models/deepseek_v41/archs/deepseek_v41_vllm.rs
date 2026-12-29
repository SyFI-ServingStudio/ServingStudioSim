//! `type: deepseek_v41_vllm`

use anyhow::{Context, Result};
use model_shared::routing::ExpertDemandSource;
use model_shared::spec::{ArchParams, ModelSpec, RoutingKind, BUILD_CONTEXT, ROUTING_KINDS};
use kernel::PerfApiBridge;
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::{
    constants, model_cfg, default_decoder_swa_bounded_replay,
};
use crate::programs::whole_model::{DeepseekV41Model, Deployment};
use crate::rules::vllm::{resolve_max_model_len, DeepseekV41VllmParallel, EP_SIZE, TP_SIZE};

/// DeepSeek-V4.1-Flash at vLLM's physical kernel boundaries on B200: TP4
/// attention and EP4 experts over the same four ranks (deployment
/// invariants). Routed demand normally comes from the capture's token
/// corpus (`routing = corpus`), the demand its MoE rows were profiled on.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct DeepseekV41Vllm {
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
    /// manifest path. Requires `routing = corpus`. All 40 routed layers
    /// share one binding over the corpus's layer axis.
    #[serde(default)]
    #[param(cache_key)]
    pub token_corpus_file: Option<String>,
    /// vLLM `--max-model-len`: the longest request, and the extent the
    /// FlashMLA prefill planner sizes its compressed-KV workspace for.
    /// Omitted, the checkpoint's `max_position_embeddings` (1048576), as
    /// vLLM defaults it; anything larger is refused.
    #[serde(default)]
    #[param(cache_key)]
    pub max_model_len: Option<u32>,
    /// vLLM's decoder SWA bounded replay (`swa_bounded_replay`, on by
    /// default): on eager steps and large PIECEWISE steps the layers from
    /// the last KV source on run only each request's last
    /// `sliding_window` rows. `false` is the counterfactual without it.
    #[serde(default = "default_decoder_swa_bounded_replay")]
    #[param(default = true, cache_key)]
    pub decoder_swa_bounded_replay: bool,
    /// vLLM `--max-num-batched-tokens` (the chunk size): the most tokens of
    /// a step, for which the engine sizes its buffers and the mega
    /// attention's prefill workspace. The worker's budget must be the same.
    #[param(cache_key)]
    pub max_num_batched_tokens: u32,
    /// The engine's `max_num_seqs` (per rank under data parallelism): the most requests running at once, and the largest request count
    /// of the FULL decode graphs. Under DeepInfer also the per-sequence state slots it reserves out of the KV budget, so it moves the token
    /// capacity; that DeepInfer's scheduler stops at it, as vLLM's does, is an assumption.
    #[param(cache_key)]
    pub max_num_seqs: u32,
    /// vLLM `--cudagraph-capture-sizes`: the PIECEWISE token sizes (the last one is the capture limit); the FULL decode graphs' request
    /// counts derive from them and `max_num_seqs` as vLLM's MRV2 runner does. `[]`: eager. Required, so that leaving it out cannot choose a
    /// price.
    pub cudagraph_capture_sizes: Vec<u32>,
}

impl DeepseekV41Vllm {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<DeepseekV41Model> {
        let model = model_cfg(&self.model)?;
        let parallel = DeepseekV41VllmParallel {
            tp_size: TP_SIZE,
            ep_size: EP_SIZE,
            gpu_name: gpu.to_string(),
            serialize_streams: false,
            decoder_swa_bounded_replay: self.decoder_swa_bounded_replay,
            max_model_len: resolve_max_model_len(self.max_model_len, model.max_position_embeddings)?,
            max_num_batched_tokens: self.max_num_batched_tokens,
            max_num_seqs: self.max_num_seqs,
            cudagraph_capture_sizes: self.cudagraph_capture_sizes.clone(),
        };
        let source = ExpertDemandSource {
            kind: self.routing,
            seed: self.routing_seed,
            num_experts: model.num_experts,
            experts_per_token: model.top_k,
            ep_size: EP_SIZE as u16,
            expert_popularity_file: self.expert_popularity_file.as_deref(),
            token_corpus_file: self.token_corpus_file.as_deref(),
            num_routed_layers: model.num_layers,
        };
        // One binding over all routed layers; one row per decode request.
        let demand = source.demand(0..model.num_layers as usize, 1)?;
        let deployment = Deployment::tensor_parallel(&model, &parallel, &demand)?.with_constants(constants(&self.model)?);
        DeepseekV41Model::build(&name, deployment, bridge).context(BUILD_CONTEXT)
    }
}

impl ArchParams for DeepseekV41Vllm {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        resolve_max_model_len(self.max_model_len, self.model.max_position_embeddings()?)
    }

    fn max_batch_tokens(&self) -> Option<u32> {
        Some(self.max_num_batched_tokens)
    }
}
