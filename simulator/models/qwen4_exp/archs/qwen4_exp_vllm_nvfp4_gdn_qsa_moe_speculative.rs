//! `type: qwen4_exp_vllm_nvfp4_gdn_qsa_moe_speculative`

use std::path::Path;

use anyhow::{ensure, Context, Result};
use model_shared::routing::ExpertDemandSource;
use model_shared::spec::{ArchParams, ModelSpec, RoutingKind, BUILD_CONTEXT, ROUTING_KINDS};
use kernel::PerfApiBridge;
use schema_derive::ParamStruct;
use serde::Deserialize;

use crate::config::{PleTableResidency, Qwen4ExpCacheDtype, Qwen4ExpDemand, Qwen4ExpModelCfg, Qwen4ExpVllmParallel};
use crate::model::UnisonQwen4ExpModel;

/// The Qwen3.8-Flash-Next capture's `--max-model-len`.
const fn default_max_model_len() -> u32 {
    131_072
}

/// The Qwen3.8-Flash-Next capture's MTP `num_speculative_tokens`.
const fn default_draft_tokens() -> u32 {
    3
}

/// [`Qwen4ExpCacheDtype`]'s serde representation.
const CACHE_DTYPES: [&str; 2] = Qwen4ExpCacheDtype::CHOICES;
/// [`PleTableResidency`]'s serde representation.
const PLE_TABLE_RESIDENCIES: [&str; 2] = PleTableResidency::CHOICES;

/// Qwen4Exp hybrid decoders (`Qwen4ExpForConditionalGeneration`, text
/// only; Qwen3.8-Flash-Next) with ModelOpt mixed-precision weights on one
/// GPU under the vLLM fork, drafting with the checkpoint's MTP layer:
/// Gated DeltaNet and QSA (sparse GQA with a compressed indexer) layers
/// joined by hyper-connections, PLE n-gram blocks, NVFP4 routed experts
/// with a BF16 shared expert, and an FP8-block MTP layer. Precisions come
/// from the checkpoint's `quantization_config`; `fp8` is not read.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct Qwen4ExpVllmNvfp4GdnQsaMoeSpeculative {
    #[serde(flatten)]
    pub model: ModelSpec,
    /// Configured context cap; each request's context is validated
    /// against it, and it sizes the QSA top-k and block-table rows.
    #[serde(default = "default_max_model_len")]
    #[param(default = 131072, cache_key)]
    pub max_model_len: u32,
    /// MTP `num_speculative_tokens`: fixes the verify width at
    /// `draft_tokens + 1`, a profiled kernel shape.
    #[serde(default = "default_draft_tokens")]
    #[param(default = 3, cache_key)]
    pub draft_tokens: u32,
    /// vLLM `--kv-cache-dtype` of the QSA KV.
    #[serde(default)]
    #[param(string, default = "fp8", choices = CACHE_DTYPES, cache_key)]
    pub kv_cache_dtype: Qwen4ExpCacheDtype,
    /// The QSA indexer's key-cache dtype.
    #[serde(default)]
    #[param(string, default = "fp8", choices = CACHE_DTYPES, cache_key)]
    pub indexer_kv_dtype: Qwen4ExpCacheDtype,
    /// Where the PLE n-gram table lives: pinned host memory over UVA
    /// (the fork's CPU offload) or HBM.
    #[serde(default)]
    #[param(string, default = "host_uva", choices = PLE_TABLE_RESIDENCIES, cache_key)]
    pub ple_table_residency: PleTableResidency,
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
    /// manifest path. Requires `routing = corpus`. Its layer axis is the
    /// body's MoE layers, then the MTP layer.
    #[serde(default)]
    #[param(cache_key)]
    pub token_corpus_file: Option<String>,
    /// vLLM `--cudagraph-capture-sizes` (FULL_AND_PIECEWISE). The graph
    /// pieces run on the token count padded up to the next captured size;
    /// a uniform verify step replays a FULL graph, so its eager breaks run
    /// padded too. Empty: no padding (eager).
    #[serde(default)]
    pub cudagraph_capture_sizes: Vec<u32>,
}

impl Qwen4ExpVllmNvfp4GdnQsaMoeSpeculative {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<UnisonQwen4ExpModel> {
        ensure!(
            self.model.num_layers.is_none() && self.model.sim_num_layers.is_none(),
            "Qwen4Exp architecture rejects num_layers/sim_num_layers overrides; the exact GDN/QSA layer schedule is required"
        );
        let model = Qwen4ExpModelCfg::from_json(Path::new(&self.model.model_config)).context("loading Qwen4Exp config")?;
        // The body's MoE layers. A corpus captured with MTP on records the MTP layer as one more.
        let num_routed_layers = model.num_layers();
        let source = ExpertDemandSource {
            kind: self.routing,
            seed: self.routing_seed,
            num_experts: model.num_experts,
            experts_per_token: model.experts_per_token,
            ep_size: 1,
            expert_popularity_file: self.expert_popularity_file.as_deref(),
            token_corpus_file: self.token_corpus_file.as_deref(),
            num_routed_layers,
        };
        // A verify step carries `draft_tokens + 1` rows per request, as does the MTP's first pass; its later passes carry one.
        let verify_width = self.draft_tokens.checked_add(1).context("speculative draft_tokens + 1 overflows u32")?;
        let body = num_routed_layers as usize;
        let demand = Qwen4ExpDemand {
            body: source.demand(0..body, verify_width)?,
            mtp: source.demand(body..body + 1, verify_width)?,
            mtp_recurrent: source.demand(body..body + 1, 1)?,
        };
        let parallel = Qwen4ExpVllmParallel {
            max_model_len: self.max_model_len,
            gpu_name: gpu.to_string(),
            cudagraph_capture_sizes: self.cudagraph_capture_sizes.clone(),
            draft_tokens: self.draft_tokens,
            kv_cache_dtype: self.kv_cache_dtype,
            indexer_kv_dtype: self.indexer_kv_dtype,
            ple_table_residency: self.ple_table_residency,
        };
        crate::build(name, &model, &parallel, &demand, bridge).context(BUILD_CONTEXT)
    }
}

impl ArchParams for Qwen4ExpVllmNvfp4GdnQsaMoeSpeculative {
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
