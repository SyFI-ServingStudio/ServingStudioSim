//! The ways this model can be deployed: one file per `arch` type and named after it, with its parameters and how they become a built
//! model. How the model computes is in [`programs`](crate::programs).

mod deepseek_v41_vllm;
mod deepseek_v41_vllm_dp_attn_ep_moe;
mod deepseek_v41_vllm_dp_attn_ep_moe_dspark;
mod deepseek_v41_vllm_dspark;
mod deepseek_v41_vllm_pp;
mod deepseek_v41_vllm_serial_streams;

use std::path::Path;

use anyhow::{Context, Result};
use model_shared::routing::ExpertDemandSource;
use model_shared::spec::{refuse_unread, ModelSpec, RoutingKind};
use kernel::expert_demand::ExpertDemand;
use language::config_constants::ConfigConstants;
use serde::Deserialize;

pub use deepseek_v41_vllm::DeepseekV41Vllm;
pub use deepseek_v41_vllm_dp_attn_ep_moe::DeepseekV41VllmDpAttnEpMoe;
pub use deepseek_v41_vllm_dp_attn_ep_moe_dspark::DeepseekV41VllmDpAttnEpMoeDspark;
pub use deepseek_v41_vllm_dspark::DeepseekV41VllmDspark;
pub use deepseek_v41_vllm_pp::DeepseekV41VllmPp;
pub use deepseek_v41_vllm_serial_streams::DeepseekV41VllmSerialStreams;

use crate::config::DeepseekV41ModelCfg;
use crate::rules::data_parallel::DeepInferEngine;
use crate::rules::dspark::DsparkCfg;
use crate::rules::engram_fetch::EngramFetch;
use crate::rules::vllm::vllm_default_cudagraph_capture_sizes;

/// The `engine` choices ([`DeepseekV41Engine`]'s serde names).
const ENGINES: [&str; 2] = ["vllm", "deepinfer"];

/// Which engine's kernels a data-parallel or pipeline arch composes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeepseekV41Engine {
    #[default]
    Vllm,
    Deepinfer,
}

fn default_decoder_swa_bounded_replay() -> bool {
    true
}

/// `decoder_swa_bounded_replay` of an arch that either engine can run: vLLM's option, on by default. DeepInfer cuts the prefill with
/// `yoco_keep_tokens`.
fn vllm_bounded_replay(engine: DeepseekV41Engine, param: Option<bool>) -> Result<bool> {
    match engine {
        DeepseekV41Engine::Vllm => Ok(param.unwrap_or_else(default_decoder_swa_bounded_replay)),
        DeepseekV41Engine::Deepinfer => {
            refuse_unread("DeepInfer's prefill cut is yoco_keep_tokens", &[("decoder_swa_bounded_replay", param.is_some())])?;
            Ok(false)
        }
    }
}

fn default_deepseek_v41_cudagraph_capture_sizes() -> Vec<u32> {
    vllm_default_cudagraph_capture_sizes(2048)
}

/// DeepSeek-V4.1-Flash's `dspark_block_size`.
const fn default_dspark_draft_tokens() -> u32 {
    5
}

fn model_cfg(spec: &ModelSpec) -> Result<DeepseekV41ModelCfg> {
    DeepseekV41ModelCfg::from_json(Path::new(&spec.model_config), spec).context("loading exact DeepSeek-V4.1-Flash model config")
}

/// Constants of the model config that are only recorded and do not affect the price.
fn constants(spec: &ModelSpec) -> Result<ConfigConstants> {
    ConfigConstants::from_json(Path::new(&spec.model_config))
}

/// The DSpark proposer's config and its MoE's demand, which is uniform: draft routes are not captured.
fn dspark_draft(spec: &ModelSpec, ep_size: u16) -> Result<(DsparkCfg, ExpertDemand)> {
    let cfg = DsparkCfg::from_json(Path::new(&spec.model_config)).context("loading the DSpark config")?;
    let source = ExpertDemandSource {
        kind: RoutingKind::Uniform,
        seed: None,
        num_experts: cfg.num_experts,
        experts_per_token: cfg.top_k,
        ep_size,
        expert_popularity_file: None,
        token_corpus_file: None,
        num_routed_layers: 1,
    };
    let demand = source.demand(0..1, 1)?;
    Ok((cfg, demand))
}

const DEEPINFER_ONLY: &str = "it is a DeepInfer option; set engine: deepinfer";

/// The DeepInfer options of an arch, `None` under vLLM; DeepInfer-only fields set under vLLM are an error.
fn deepinfer_engine(
    engine: DeepseekV41Engine,
    num_redundant_experts: u32,
    yoco_keep_tokens: u32,
    engram_fetch: EngramFetch,
    force_load_balance: bool,
    prefill_chunk_tokens: u32,
    max_num_seqs: u32,
) -> Result<Option<DeepInferEngine>> {
    match engine {
        DeepseekV41Engine::Vllm => {
            refuse_unread(
                DEEPINFER_ONLY,
                &[
                    ("num_redundant_experts", num_redundant_experts != 0),
                    ("yoco_keep_tokens", yoco_keep_tokens != 0),
                    ("force_load_balance", force_load_balance),
                    ("prefill_chunk_tokens", prefill_chunk_tokens != 0),
                ],
            )?;
            Ok(None)
        }
        DeepseekV41Engine::Deepinfer => Ok(Some(DeepInferEngine {
            num_redundant_experts,
            yoco_keep_tokens: (yoco_keep_tokens > 0).then_some(yoco_keep_tokens),
            engram_fetch: engram_fetch.fetches(),
            force_load_balance,
            prefill_chunk_tokens: (prefill_chunk_tokens > 0).then_some(prefill_chunk_tokens),
            max_num_seqs,
        })),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kernel::PerfApiBridge;
    use model_testing::test_support::config_file;
    use serde_json::{json, Value};

    /// The error of the DP + DSpark arch with one param added.
    fn refusal(engine: &str, param: &str, value: Value) -> String {
        let mut arch = json!({ "model_config": config_file("deepseek_v41_flash.json"), "fp8": true, "routing": "uniform", "engine": engine,
            "max_num_batched_tokens": 4096, "max_num_seqs": 64 });
        arch[param] = value;
        let arch: DeepseekV41VllmDpAttnEpMoeDspark = serde_json::from_value(arch).unwrap();
        arch.build("test".into(), "NVIDIA B200", &PerfApiBridge::structure_only()).map(|_| ()).unwrap_err().to_string()
    }

    #[test]
    fn an_option_of_the_other_engine_is_refused_by_name() {
        for param in ["deepinfer_graph_interval", "deepinfer_draft_graph_interval", "yoco_keep_tokens", "num_redundant_experts"] {
            assert!(refusal("vllm", param, json!(32)).starts_with(&format!("{param} would do nothing")), "{param}");
        }
        assert!(refusal("deepinfer", "decoder_swa_bounded_replay", json!(false)).starts_with("decoder_swa_bounded_replay would do nothing"));
        assert!(refusal("deepinfer", "cudagraph_capture_sizes", json!([64])).starts_with("cudagraph_capture_sizes would do nothing"));
        assert!(refusal("vllm", "routing_seed", json!(1)).contains("routing_seed"));
    }
}
