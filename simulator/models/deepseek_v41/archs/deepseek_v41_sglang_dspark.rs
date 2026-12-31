//! `type: deepseek_v41_sglang_dspark`

use anyhow::{Context, Result};
use common::Fabric;
use kernel::PerfApiBridge;
use model_shared::routing::ExpertDemandSource;
use model_shared::spec::{ArchParams, ModelSpec, RoutingKind, BUILD_CONTEXT, MARGINAL_ROUTING_KINDS, ROUTING_KINDS};
use schema_derive::ParamStruct;
use serde::Deserialize;

use super::{constants, default_decoder_swa_bounded_replay, model_cfg};
use crate::programs::sglang::{DeepseekV41SglangModel, Deployment};
use crate::rules::dspark::DsparkCfg;
use crate::rules::sglang::{default_decode_graph_sizes, EngramPlacement, SglangEngine, GPUS, TAIL_GRAPH_MAX_ROWS};
use crate::rules::vllm::resolve_max_model_len;

/// The `fabric` choices: the cards have no NVLink.
const FABRICS: [&str; 2] = ["pcie", "pcie_p2p"];
/// The `engram_placement` choices ([`EngramPlacement`]'s serde names).
const ENGRAM_PLACEMENTS: [&str; 2] = ["host_shared", "host_private"];

const fn default_tail_graph_max_rows() -> u32 {
    TAIL_GRAPH_MAX_ROWS
}

/// DeepSeek-V4.1-Flash with its DSpark draft on SGLang (9d547e19): TP4 attention and EP4 experts on four GPUs without NVLink, with the
/// kernels SGLang picks on SM120. A step is a pure decode or a pure prefill. Greedy sampling only: a step has the launches that greedy
/// requests take, and a workload cannot ask for others.
///
/// Approximations: launches that only prepare indices or positions are left out. The tail of a prefill runs from its graph from the first
/// step on, as in a server that has already seen a full chunk.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
pub struct DeepseekV41SglangDspark {
    #[serde(flatten)]
    pub model: ModelSpec,
    /// Which experts the target's tokens go to: `uniform` (synthetic, even load), `random` (synthetic, skewed by `routing_seed`),
    /// `popularity` (measured loads, `expert_popularity_file`) or `corpus` (recorded routes, `token_corpus_file`).
    #[param(string, choices = ROUTING_KINDS, cache_key)]
    pub routing: RoutingKind,
    #[serde(default)]
    #[param(cache_key)]
    pub routing_seed: Option<u64>,
    #[serde(default)]
    #[param(cache_key)]
    pub expert_popularity_file: Option<String>,
    /// The target's per-token routes (`routing = corpus`), recorded at the verify width when available.
    #[serde(default)]
    #[param(cache_key)]
    pub token_corpus_file: Option<String>,
    /// Which experts the draft's tokens go to, as `routing`. The draft has fewer experts than the target, so it needs a file of its own.
    #[param(string, choices = MARGINAL_ROUTING_KINDS, cache_key)]
    pub draft_routing: RoutingKind,
    #[serde(default)]
    #[param(cache_key)]
    pub draft_routing_seed: Option<u64>,
    /// Loads of the draft's experts (`draft_routing = popularity`), one entry per draft layer.
    #[serde(default)]
    #[param(cache_key)]
    pub draft_expert_popularity_file: Option<String>,
    /// SGLang `--context-length`; absent, the model's.
    #[serde(default)]
    #[param(cache_key)]
    pub max_model_len: Option<u32>,
    /// SGLang `--max-running-requests`. It also sizes the decode graphs and the sliding-window cache. A run writes it as the worker's
    /// `max_num_seqs`.
    #[param(cache_key)]
    pub max_running_requests: u32,
    /// SGLang `--chunked-prefill-size`: most tokens of a prefill step. A run writes it as the worker's `max_batch_tokens`.
    #[param(cache_key)]
    pub chunked_prefill_size: u32,
    /// Request counts of the decode graphs (`--cuda-graph-bs-decode`), ending at `max_running_requests`. Empty or absent: the list the
    /// engine makes for `max_running_requests`.
    #[serde(default)]
    #[param(cache_key)]
    pub decode_graph_sizes: Vec<u32>,
    /// Tokens drafted per request and step (`--speculative-dspark-block-size`; SGLang's `--speculative-num-draft-tokens` is one more).
    #[param(cache_key)]
    pub draft_tokens: u32,
    /// `--enable-decoder-swa-bounded-replay`: from layer 20 on a prefill runs only each request's last 128 tokens. The engine's default.
    #[serde(default = "default_decoder_swa_bounded_replay")]
    #[param(default = true, cache_key)]
    pub decoder_swa_bounded_replay: bool,
    /// `SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS`: most of those rows that run from a graph. 0: none do. Must be 0 without the replay.
    #[serde(default = "default_tail_graph_max_rows")]
    #[param(default = 2048, cache_key)]
    pub tail_graph_max_rows: u32,
    /// Where the Engram tables are.
    ///
    /// - `host_shared`: one copy in host memory for the four ranks, `--engram-config '{"placement":"cpu","replication":"per_node"}'`.
    /// - `host_private`: each rank holds a quarter, and an all-reduce adds their rows. `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1` selects this
    ///   in 9d547e19; in v0.5.23 the same variable meant one shared copy.
    ///
    /// Host requirement of `host_shared`: huge pages for shared memory, that is
    /// `/sys/kernel/mm/transparent_hugepage/shmem_enabled` set to `advise`, `within_size` or `always`. Without them the engine still starts,
    /// but the table is on 4 KiB pages and the engine itself warns of lookups about ten times slower. No price here covers that case.
    ///
    /// Where a shared table could not be measured, a preset can price it on an approximation: in its backend map (`backends_file`),
    /// `verify.engram.lookup` and `prefill.engram.lookup` on `sglang_triton_anonymous_table`. Those rows are of one GPU that reads the
    /// whole table from its own process's anonymous huge pages, so the four ranks' contention for host memory is not in them.
    ///
    /// Tables in GPU memory are not offered: they do not fit beside the model on 96 GB cards, and no check here would say so.
    #[param(string, choices = ENGRAM_PLACEMENTS, cache_key)]
    pub engram_placement: EngramPlacement,
    /// What NCCL runs on. `pcie`: through host memory. `pcie_p2p`: the GPUs read each other's memory.
    #[param(string, choices = FABRICS, cache_key)]
    pub fabric: Fabric,
}

impl DeepseekV41SglangDspark {
    pub fn build(&self, name: String, gpu: &str, bridge: &PerfApiBridge) -> Result<DeepseekV41SglangModel> {
        let model = model_cfg(&self.model)?;
        let dspark = DsparkCfg::from_json(self.model.model_config.as_ref()).context("loading the DSpark config")?;
        anyhow::ensure!(matches!(self.fabric, Fabric::Pcie | Fabric::PcieP2p), "fabric must be one of {FABRICS:?}, got {}", self.fabric.as_str());
        let engine = SglangEngine {
            gpu_name: gpu.to_string(),
            fabric: self.fabric,
            max_model_len: resolve_max_model_len(self.max_model_len, model.max_position_embeddings)?,
            max_running_requests: self.max_running_requests,
            chunked_prefill_size: self.chunked_prefill_size,
            decode_graph_sizes: if self.decode_graph_sizes.is_empty() { default_decode_graph_sizes(self.max_running_requests) } else { self.decode_graph_sizes.clone() },
            draft_tokens: self.draft_tokens,
            decoder_swa_bounded_replay: self.decoder_swa_bounded_replay,
            tail_graph_max_rows: self.tail_graph_max_rows,
            engram: self.engram_placement,
        };
        let verify_rows = self.draft_tokens.checked_add(1).context("draft_tokens + 1 overflows u32")?;
        let target = ExpertDemandSource {
            kind: self.routing,
            seed: self.routing_seed,
            num_experts: model.num_experts,
            experts_per_token: model.top_k,
            ep_size: GPUS as u16,
            expert_popularity_file: self.expert_popularity_file.as_deref(),
            token_corpus_file: self.token_corpus_file.as_deref(),
            num_routed_layers: model.num_layers,
        };
        let draft = ExpertDemandSource {
            kind: self.draft_routing,
            seed: self.draft_routing_seed,
            num_experts: dspark.num_experts,
            experts_per_token: dspark.top_k,
            ep_size: GPUS as u16,
            expert_popularity_file: self.draft_expert_popularity_file.as_deref(),
            token_corpus_file: None,
            num_routed_layers: dspark.num_draft_layers,
        };
        let demand = target.demand(0..model.num_layers as usize, verify_rows)?;
        let draft_demand = draft.demand(0..dspark.num_draft_layers as usize, self.draft_tokens).context("the draft's routing (draft_routing, draft_expert_popularity_file)")?;
        let deployment = Deployment::new(engine, model, dspark, constants(&self.model)?, demand, draft_demand)?;
        DeepseekV41SglangModel::build(&name, deployment, bridge).context(BUILD_CONTEXT)
    }
}

impl ArchParams for DeepseekV41SglangDspark {
    fn model(&self) -> &ModelSpec {
        &self.model
    }

    fn max_model_len(&self) -> Result<u32> {
        resolve_max_model_len(self.max_model_len, self.model.max_position_embeddings()?)
    }

    fn draft_tokens(&self) -> Option<u32> {
        Some(self.draft_tokens)
    }

    fn separates_prefill_and_decode(&self) -> bool {
        true
    }
}
