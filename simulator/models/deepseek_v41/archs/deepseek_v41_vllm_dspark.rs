//! `type: deepseek_v41_vllm_dspark`

use anyhow::{Context, Result};
use model_shared::routing::ExpertDemandSource;
use model_shared::spec::{ArchParams, ModelSpec, RoutingKind, BUILD_CONTEXT, ROUTING_KINDS};
use kernel::PerfApiBridge;
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::{
    constants, dspark_draft, model_cfg, default_decoder_swa_bounded_replay, default_deepseek_v41_cudagraph_capture_sizes, default_dspark_draft_tokens,
};
use crate::programs::whole_model::{DeepseekV41SpeculativeModel, Deployment};
use crate::rules::vllm::{resolve_max_model_len, DeepseekV41VllmParallel, EP_SIZE, TP_SIZE};

/// The DeepSeek-V4.1 target driven by its **DSpark** proposer
/// (`--speculative-config {"method":"dspark"}`): three SWA-only draft
/// layers drafting a `draft_tokens` block in one pass, then that many
/// sequential Markov steps. TP4 attention + EP4 experts as the target.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct DeepseekV41VllmDspark {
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
    #[serde(default = "default_decoder_swa_bounded_replay")]
    #[param(default = true, cache_key)]
    pub decoder_swa_bounded_replay: bool,
    /// vLLM `--max-num-batched-tokens`, as for `deepseek_v41_vllm`.
    #[param(cache_key)]
    pub max_num_batched_tokens: u32,
    /// The engine's `max_num_seqs`, as for `deepseek_v41_vllm`.
    #[param(cache_key)]
    pub max_num_seqs: u32,
    /// vLLM `--cudagraph-capture-sizes`, as for `deepseek_v41_vllm`; the
    /// FULL verify and draft graphs' request counts derive from it at the
    /// verify width. Omitted: vLLM's default list up to 2048. Empty: eager.
    #[serde(default = "default_deepseek_v41_cudagraph_capture_sizes")]
    pub cudagraph_capture_sizes: Vec<u32>,
}

impl DeepseekV41VllmDspark {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<DeepseekV41SpeculativeModel> {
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
        let (dspark, draft_demand) = dspark_draft(&self.model, EP_SIZE as u16)?;
        let verify_width = self.draft_tokens.checked_add(1).context("speculative draft_tokens + 1 overflows u32")?;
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
        // The target verifies the drafted tokens plus the one they extend.
        let demand = source.demand(0..model.num_layers as usize, verify_width)?;
        let deployment = Deployment::tensor_parallel_dspark(&model, &parallel, &demand, &dspark, &draft_demand, self.draft_tokens)?;
        DeepseekV41SpeculativeModel::build(&name, deployment.with_constants(constants(&self.model)?), bridge).context(BUILD_CONTEXT)
    }
}

impl ArchParams for DeepseekV41VllmDspark {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        resolve_max_model_len(self.max_model_len, self.model.max_position_embeddings()?)
    }

    fn max_batch_tokens(&self) -> Option<u32> {
        Some(self.max_num_batched_tokens)
    }

    fn draft_tokens(&self) -> Option<u32> {
        Some(self.draft_tokens)
    }
}
