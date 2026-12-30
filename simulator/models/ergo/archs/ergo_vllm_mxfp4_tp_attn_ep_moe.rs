//! `type: ergo_vllm_mxfp4_tp_attn_ep_moe`

use model_shared::cuda_graphs::CudaGraphs;
use anyhow::{Context, Result};
use model_shared::routing::ExpertDemandSource;
use model_shared::spec::{ArchParams, ModelSpec, RoutingKind, BUILD_CONTEXT, ROUTING_KINDS};
use kernel::PerfApiBridge;
use language::compile::LayerFolding;
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::{model_cfg, ATTENTION};
use crate::config::ErgoParallel;
use crate::UnisonErgoModel;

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

const fn default_fused_ag_min_rows() -> u32 {
    2048
}

const fn default_fused_rs_min_rows() -> u32 {
    1024
}

/// Amazon Ergo MXFP4 (`ErgoForCausalLM`, 64 layers: 1 dense + 63 MoE)
/// under vLLM (`amazon-fmr-ergo`, `deep_gemm_mega_moe`, sequence-parallel
/// residual, FlashInfer + TRT-LLM attention) WITHOUT speculative decoding
/// (`k=0`, `IterwiseUnifiedModel`): supports `TP{8,4,2,1} x DP{1,2,4,8}`
/// with `EP = TP * DP`, BF16 SWA-512 + FP8 global KV by default, and `deployment: pd`.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct ErgoVllmMxfp4TpAttnEpMoe {
    #[serde(flatten)]
    pub model: ModelSpec,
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
    #[serde(default = "default_fused_ag_min_rows")]
    #[param(default = 2048, cache_key)]
    pub fused_ag_min_rows: u32,
    #[serde(default = "default_fused_rs_min_rows")]
    #[param(default = 1024, cache_key)]
    pub fused_rs_min_rows: u32,
    /// Target attention. `mixed_kv` uses 32-token pages with BF16 sliding-window and FP8 global KV.
    /// `paged_fp8` fuses Q quantization and KV writes and uses 64-token pages with FP8 Q/K/V throughout.
    #[serde(default)]
    #[param(string, choices = ATTENTION, default = "mixed_kv", cache_key)]
    pub attention: crate::config::TargetAttention,
    /// How many CTAs a `paged_fp8` decode call splits each request's KV over on global-attention layers. `flashinfer_count` (its
    /// default): FlashInfer's own count, `max(1, SMs / (batch · KV heads))`. `raised_to_32`: 32 where that count
    /// is lower, as SGLang does with `SGLANG_TRTLLM_MHA_FULL_ATTN_KV_SPLITS=32` and `..._MIN_BS=1`. Refused with `mixed_kv`, which
    /// has no such choice.
    #[serde(default)]
    #[param(string, choices = super::DECODE_KV_SPLITS, cache_key)]
    pub decode_kv_splits: Option<crate::config::DecodeKvSplits>,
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

impl ErgoVllmMxfp4TpAttnEpMoe {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<UnisonErgoModel> {
        let model = model_cfg(&self.model)?;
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
        let demand = source.demand(0..model.num_moe_layers() as usize, 1)?;
        let parallel = ErgoParallel {
            tp_size: self.tp_size,
            dp_size: self.dp_size,
            gpu_name: gpu.to_string(),
            max_model_len: self.max_model_len,
            max_batch_tokens: self.max_batch_tokens,
            decode_kv_splits: self.decode_kv_splits,
            graphs: CudaGraphs::from_split_sizes(&self.prefill_cudagraph_capture_token_sizes, &self.decode_cudagraph_capture_request_sizes, 1),
            draft_tokens: 0,
            fused_ag_min_rows: self.fused_ag_min_rows,
            fused_rs_min_rows: self.fused_rs_min_rows,
            residual: Default::default(),
            expert_exchange: None,
            attention: self.attention,
            all_reduce: Default::default(),
            logits_exchange: Default::default(),
            backends: Default::default(),
        };
        crate::build(name, &model, None, parallel, &demand, LayerFolding::AllIdentical, bridge).context(BUILD_CONTEXT)
    }
}

impl ArchParams for ErgoVllmMxfp4TpAttnEpMoe {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        Ok(self.max_model_len)
    }
}
