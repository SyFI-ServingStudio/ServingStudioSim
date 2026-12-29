//! `type: deepseek_v4_vllm_serial_streams`

use anyhow::{Context, Result};
use model_shared::routing::resolve_routing_source;
use model_shared::spec::{ArchParams, ModelSpec, RoutingKind, BUILD_CONTEXT, MARGINAL_ROUTING_KINDS};
use kernel::PerfApiBridge;
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::{constants, model_cfg, EP_SIZE};
use crate::config::DeepseekV4VllmParallel;
use crate::model::{DeepseekV4Model, Deployment};

/// The same physical DeepSeek kernels with each source-level parallel
/// region serialized. This is an explicit alignment counterfactual, not a
/// hidden runtime knob on the production selector.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct DeepseekV4VllmSerialStreams {
    #[serde(flatten)]
    pub model: ModelSpec,
    /// Which experts tokens go to: `uniform` (synthetic, even load), `random` (synthetic, skewed by `routing_seed`)
    /// or `popularity` (measured loads, `expert_popularity_file`).
    #[param(string, choices = MARGINAL_ROUTING_KINDS, cache_key)]
    pub routing: RoutingKind,
    #[serde(default)]
    #[param(cache_key)]
    pub routing_seed: Option<u64>,
    #[serde(default)]
    #[param(cache_key)]
    pub expert_popularity_file: Option<String>,
    /// vLLM `--max-num-batched-tokens`: the most tokens of a step, for which the engine sizes the mega MoE's buffer. The worker's
    /// budget must be the same.
    #[param(cache_key)]
    pub max_num_batched_tokens: u32,
}

impl DeepseekV4VllmSerialStreams {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<DeepseekV4Model> {
        let model = model_cfg(&self.model)?;
        let routing = resolve_routing_source(
            self.routing,
            self.routing_seed,
            model.num_experts.get(),
            EP_SIZE,
            model.num_layers,
            model.top_k,
            self.expert_popularity_file.as_deref(),
        )?;
        let parallel = DeepseekV4VllmParallel {
            ep_size: EP_SIZE,
            nvl_num_gpu: EP_SIZE,
            gpu_name: gpu.to_string(),
            serialize_streams: true,
            max_num_batched_tokens: self.max_num_batched_tokens,
        };
        let deployment = Deployment::new(&model, &parallel, &routing)?.with_constants(constants(&self.model)?);
        DeepseekV4Model::build(&name, deployment, bridge).context(BUILD_CONTEXT)
    }
}

impl ArchParams for DeepseekV4VllmSerialStreams {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        self.model.max_position_embeddings()
    }

    fn max_batch_tokens(&self) -> Option<u32> {
        Some(self.max_num_batched_tokens)
    }
}
