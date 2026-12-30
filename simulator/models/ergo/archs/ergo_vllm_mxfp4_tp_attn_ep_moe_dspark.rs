//! `type: ergo_vllm_mxfp4_tp_attn_ep_moe_dspark`

use model_shared::cuda_graphs::CudaGraphs;
use std::path::Path;

use anyhow::{ensure, Context, Result};
use model_shared::dspark_draft::DsparkConfig;
use model_shared::routing::ExpertDemandSource;
use model_shared::spec::{ArchParams, ModelSpec, RoutingKind, BUILD_CONTEXT, ROUTING_KINDS};
use kernel::PerfApiBridge;
use language::compile::LayerFolding;
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::model_cfg;
use crate::config::ErgoParallel;
use crate::UnisonErgoModel;

const RESIDUALS: [&str; 2] = ["sequence_parallel", "replicated"];

const fn default_tp_size() -> u16 {
    8
}

const fn default_dp_size() -> u16 {
    1
}

const fn default_max_model_len() -> u32 {
    131_072
}

const fn default_max_batch_tokens() -> u32 {
    8192
}

const fn default_draft_tokens() -> u32 {
    8
}

const fn default_fused_ag_min_rows() -> u32 {
    2048
}

const fn default_fused_rs_min_rows() -> u32 {
    1024
}

/// Amazon Ergo MXFP4 (`ErgoForCausalLM`, 64 layers: 1 dense + 63 MoE)
/// under vLLM (`amazon-fmr-ergo`, `deep_gemm_mega_moe`, sequence-parallel
/// residual, FlashInfer + TRT-LLM attention) verifying the DSpark block
/// proposer: TP{8,4,2,1} x DP{1,2,4,8} attention and L0 dense MLP, EP=TP*DP
/// MegaMoE, BF16 SWA-512 + FP8 Global KV, DSpark k=8.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct ErgoVllmMxfp4TpAttnEpMoeDspark {
    #[serde(flatten)]
    pub model: ModelSpec,
    /// The DSpark checkpoint config (default `model/config/ergo_dspark.json`).
    #[serde(default, alias = "draft_model_config")]
    #[param(cache_key)]
    pub draft_config: Option<String>,
    #[serde(default = "default_tp_size")]
    #[param(default = 8, cache_key)]
    pub tp_size: u16,
    #[serde(default = "default_dp_size")]
    #[param(default = 1, cache_key)]
    pub dp_size: u16,
    #[serde(default = "default_max_model_len")]
    #[param(default = 131072, cache_key)]
    pub max_model_len: u32,
    #[serde(default = "default_max_batch_tokens")]
    #[param(default = 8192, cache_key)]
    pub max_batch_tokens: u32,
    #[serde(default = "default_draft_tokens")]
    #[param(default = 8, cache_key)]
    pub draft_tokens: u32,
    #[serde(default = "default_fused_ag_min_rows")]
    #[param(default = 2048, cache_key)]
    pub fused_ag_min_rows: u32,
    #[serde(default = "default_fused_rs_min_rows")]
    #[param(default = 1024, cache_key)]
    pub fused_rs_min_rows: u32,
    /// Keep a shard of the residual on each TP rank, or all rows on every
    /// rank with TP all-reduces. The replicated layout requires DP1
    /// and measured one- and two-shot IPC curves (available on 8x B200).
    #[serde(default)]
    #[param(string, choices = RESIDUALS, default = "sequence_parallel", cache_key)]
    pub residual: crate::config::ResidualLayout,
    /// Optional calibration for large NCCL all-reduces of target and draft.
    /// Defaults to 1. IPC and the logits exchange keep their measured cost.
    #[serde(default)]
    #[param(cache_key)]
    pub nccl_allreduce_time_scale: Option<f64>,
    /// Scale prefill attention time and energy when using BF16 measurements
    /// to estimate another implementation, e.g. FP8 Q/K/V. Defaults to 1.
    #[serde(default)]
    #[param(cache_key)]
    pub prefill_attn_time_scale: Option<f64>,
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
    /// Recorded per-token routes (`routing = corpus`), 63 MoE layers.
    #[serde(default)]
    #[param(cache_key)]
    pub token_corpus_file: Option<String>,
    /// vLLM `--compilation-config` `prefill_cudagraph_capture_token_sizes`: a step with prefill pads its tokens to the next size.
    /// `[]`: such steps run without CUDA graphs. Required: a missing list would choose a price without saying so.
    #[param(cache_key)]
    pub prefill_cudagraph_capture_token_sizes: Vec<u32>,
    /// `decode_cudagraph_capture_request_sizes`: a decode-only step pads its requests to the next size. `[]`: no CUDA graphs.
    #[param(cache_key)]
    pub decode_cudagraph_capture_request_sizes: Vec<u32>,
}

impl ErgoVllmMxfp4TpAttnEpMoeDspark {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<UnisonErgoModel> {
        let model = model_cfg(&self.model)?;
        let draft = DsparkConfig::from_json(Path::new(self.draft_config.as_deref().unwrap_or("model/config/ergo_dspark.json")))?;
        ensure!(
            self.draft_tokens == draft.block_size,
            "DSpark drafts its whole block: draft_tokens must be {}, got {}",
            draft.block_size,
            self.draft_tokens
        );
        let source = ExpertDemandSource {
            kind: self.routing,
            seed: self.routing_seed,
            num_experts: model.num_experts,
            experts_per_token: model.num_experts_per_tok,
            ep_size: self.tp_size * self.dp_size,
            expert_popularity_file: self.expert_popularity_file.as_deref(),
            token_corpus_file: self.token_corpus_file.as_deref(),
            num_routed_layers: model.num_moe_layers(),
        };
        let demand = source.demand(0..model.num_moe_layers() as usize, self.draft_tokens + 1)?;
        let parallel = ErgoParallel {
            tp_size: self.tp_size,
            dp_size: self.dp_size,
            gpu_name: gpu.to_string(),
            max_model_len: self.max_model_len,
            max_batch_tokens: self.max_batch_tokens,
            graphs: CudaGraphs::from_split_sizes(&self.prefill_cudagraph_capture_token_sizes, &self.decode_cudagraph_capture_request_sizes, self.draft_tokens + 1),
            draft_tokens: self.draft_tokens,
            fused_ag_min_rows: self.fused_ag_min_rows,
            fused_rs_min_rows: self.fused_rs_min_rows,
            residual: self.residual,
            backends: Default::default(),
        };
        let calibration = crate::calibration::Calibration::new(
            self.nccl_allreduce_time_scale,
            self.prefill_attn_time_scale,
        )?;
        let mut built = crate::build(
            name,
            &model,
            Some(&draft),
            parallel,
            &demand,
            LayerFolding::AllIdentical,
            bridge,
        )
        .context(BUILD_CONTEXT)?;
        built.calibration = calibration.slots(&built.forward);
        Ok(built)
    }
}

impl ArchParams for ErgoVllmMxfp4TpAttnEpMoeDspark {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        Ok(self.max_model_len)
    }

    fn draft_tokens(&self) -> Option<u32> {
        Some(self.draft_tokens)
    }
}
