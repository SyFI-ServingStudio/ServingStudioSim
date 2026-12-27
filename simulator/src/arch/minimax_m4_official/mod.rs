//! MiniMax's two production decode graphs from MSA nv_dev, on one eight-rank
//! B300 node, priced from launches measured inside those graphs:
//!
//! - `minimax_m4_official_dcp8`: one request, target K and index keys split
//!   over all eight ranks by sequence (decode context parallelism).
//! - `minimax_m4_official_tp7_batch`: up to `max_requests` requests, rank 0
//!   owns the indexer and ranks 1..8 attention, with captured request-count
//!   segments (1, 2..4, ..., 33..64) and a fixed page pool.
//!
//! Each rank's graph is composed separately (draft, verify head, target
//! layers with their attention/index roles and the fused MoE half), and the
//! step costs the slowest rank (`Max` over eight rank sums).
//!
//! The plans run on the `speculative` worker. Each step is one captured
//! verify graph of `draft_tokens + 1` rows per request; a request's first
//! step is the one-token append after its resident prefix (`runs_as_decode`),
//! which the graph runs as a request at that history with one committed row.
//! The plan's request capacity is the worker's running-request cap
//! ([`SpeculativeUnifiedModel::max_running_requests`]).
pub(crate) mod kv;
pub(crate) mod weights;
use std::ops::Range;
use std::path::{Path, PathBuf};

use crate::arch::contract::{
    runs_as_decode, SpeculativeArchGroupInput, SpeculativeArchInput, SpeculativeUnifiedModel,
};
use crate::arch::ergo_vllm_mxfp4_tp_attn_ep_moe_dspark::ErgoDsparkCfg;
use crate::arch::kv_layout::KvCacheLayout;
use crate::arch::minimax_m4_ep_moe_dspark::MinimaxM4ModelCfg;
use crate::arch::weight_layout::WeightLayout;
use crate::timing::bridge::DType;
use crate::timing::kernels::OfficialTargetAttentionKernelInput;
use crate::timing::{
    CostManifest, CostNode, CostTree, CostTreeBuilder, Evaluator, FlatCostNode, LeafMetrics,
    PerfApiBridge, SlotInput,
};
use crate::worklet::minimax_m4_official_ffn::{
    MinimaxM4OfficialFfn, MinimaxM4OfficialFfnConfig, OfficialFfnRouting, RouterGeometry,
};
use crate::worklet::official_dspark::{
    OfficialDsparkWorklet, OfficialDsparkWorkletConfig, OfficialDsparkWorkletInput,
};
use crate::worklet::official_target_attention_tp::{
    official_target_ia_roles, OfficialTargetAttentionTpWorklet,
    OfficialTargetAttentionTpWorkletConfig,
};
use crate::worklet::official_verify_head_tp::{
    OfficialVerifyHeadTpConfig, OfficialVerifyHeadTpWorklet,
};
use anyhow::{ensure, Result};

pub(crate) const BACKEND: &str = "minimax_msa_v2_sm103";
pub(crate) const RANKS: u32 = 8;
pub(crate) const PAGE_TOKENS: u32 = kv::TP7_PAGE_TOKENS;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OfficialStack {
    Dcp8,
    Tp7Batch,
}

impl OfficialStack {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Dcp8 => "dcp8",
            Self::Tp7Batch => "tp7_batch",
        }
    }
}

pub struct Plan {
    pub stack: OfficialStack,
    pub max_context: u32,
    pub max_requests: u32,
    pub pool_pages: Option<u64>,
    pub router_bias: Option<f64>,
    pub request_block_popularity_file: Option<PathBuf>,
}

pub(crate) struct ModelConfig {
    pub(crate) target: MinimaxM4ModelCfg,
    pub(crate) draft: ErgoDsparkCfg,
    pub(crate) lookahead: u32,
    pub(crate) positions: u32,
    pub(crate) plan: Plan,
    pub(crate) routing: OfficialFfnRouting,
}

impl ModelConfig {
    pub(crate) fn read(target: &Path, draft: &Path, plan: Plan, draft_tokens: u32) -> Result<Self> {
        #[derive(serde::Deserialize)]
        struct Source {
            index_lookahead_layers: u32,
            max_position_embeddings: u32,
            kv_cache_dtype: String,
            quantization_config: serde_json::Value,
        }
        let source: Source = serde_json::from_reader(std::fs::File::open(target)?)?;
        let target = MinimaxM4ModelCfg::from_json(target)?;
        let draft = ErgoDsparkCfg::from_json(draft)?;
        ensure!(
            source.quantization_config["routed_experts"] == "nvfp4"
                && target.intermediate_size
                    == target.num_experts_per_tok * target.moe_intermediate_size
                && source.quantization_config["dense_ffn"] == "mxfp8"
                && source.quantization_config["index_cache"] == "nvfp4"
                && source.kv_cache_dtype == "fp8_e4m3",
            "unsupported official target quantization"
        );
        ensure!(
            draft.block_size == draft_tokens
                && draft.hidden_size == target.hidden_size
                && draft.vocab_size == target.vocab_size
                && source.index_lookahead_layers <= target.num_hidden_layers,
            "incompatible target, draft or lookahead geometry"
        );
        ensure!(
            (1..=source.max_position_embeddings).contains(&plan.max_context),
            "invalid maximum context"
        );
        ensure!(
            match plan.stack {
                OfficialStack::Dcp8 => plan.max_requests == 1 && plan.pool_pages.is_none(),
                OfficialStack::Tp7Batch =>
                    (1..=64).contains(&plan.max_requests) && plan.pool_pages.is_some_and(|p| p > 0),
            },
            "invalid physical page pool or plan request capacity"
        );
        let routing = OfficialFfnRouting::load(
            plan.request_block_popularity_file.as_deref(),
            plan.stack.name(),
            plan.router_bias,
            plan.max_requests,
            RouterGeometry {
                layers: target.num_hidden_layers as usize,
                dense_layers: target.first_k_dense_replace as usize,
                experts: target.n_routed_experts,
                top_k: target.num_experts_per_tok,
                verify_rows: draft.block_size + 1,
            },
        )?;
        Ok(Self {
            target,
            draft,
            lookahead: source.index_lookahead_layers,
            positions: source.max_position_embeddings,
            routing,
            plan,
        })
    }
}

struct LayerGroup {
    range: Range<u32>,
    attention: Vec<OfficialTargetAttentionTpWorklet>,
}

struct RankGraph {
    layers: Vec<LayerGroup>,
    ffn: MinimaxM4OfficialFfn,
    head: OfficialVerifyHeadTpWorklet,
    single_draft: OfficialDsparkWorklet,
    batch_draft: Option<OfficialDsparkWorklet>,
}

impl RankGraph {
    fn build(
        name: &str,
        cfg: &ModelConfig,
        gpu: &str,
        rank: u32,
        bridge: &PerfApiBridge,
    ) -> Result<Self> {
        let model = &cfg.target;
        let draft = &cfg.draft;
        let plan = &cfg.plan;
        let stack = plan.stack.name();
        let width = draft.block_size + 1;
        let max_batch = plan.max_requests;
        let rank_name = format!("{name}.rank{rank}");
        let single = plan.stack == OfficialStack::Dcp8;
        let dense = model.first_k_dense_replace;
        let depth = model.num_hidden_layers;
        let ffn = MinimaxM4OfficialFfn::build(
            &format!("{rank_name}.target"),
            &MinimaxM4OfficialFfnConfig {
                gpu_name: gpu.into(),
                backends: vec![BACKEND],
                stack: stack.into(),
                rank_role: (if single {
                    "all"
                } else if rank == 0 {
                    "index"
                } else {
                    "attention"
                })
                .into(),
                hidden_size: model.hidden_size.into(),
                intermediate_size: model.moe_intermediate_size.into(),
                num_experts: model.n_routed_experts.into(),
                top_k: model.num_experts_per_tok,
                input_dtype: DType::Bf16,
                dense_weight_format: DType::Mxfp8E4m3,
                routed_weight_format: DType::Nvfp4E2m1,
                dense_depth: dense as usize,
                layer_count: depth as usize,
                max_batch,
            },
            &cfg.routing,
            bridge,
        )?;
        let mut layers = Vec::new();
        let roles = |layer| official_target_ia_roles(stack, rank, layer, depth, cfg.lookahead);
        let mut begin = 0;
        while begin < depth {
            let mut end = begin + 1;
            while end < depth
                && (end < dense) == (begin < dense)
                && end + 1 < depth
                && roles(end) == roles(begin)
            {
                end += 1;
            }
            let mut attention = Vec::new();
            for &operation in roles(begin) {
                let config = OfficialTargetAttentionTpWorkletConfig {
                    gpu_name: gpu.into(),
                    backends: vec![BACKEND],
                    stack: stack.into(),
                    operation: operation.into(),
                    rank,
                    max_requests: max_batch,
                    max_context_len: cfg.positions,
                    // The plan bounds the committed history. The L1 envelope
                    // includes the verify rows as well as that prefix.
                    deployment_max_context_len: Some(
                        plan.max_context.saturating_add(width).min(cfg.positions),
                    ),
                    verify_width: width,
                    block_size: model.sparse_block_size,
                    top_k_blocks: model.sparse_topk_blocks,
                    page_tokens: PAGE_TOKENS,
                    pool_pages: plan.pool_pages,
                };
                let name = format!(
                    "{rank_name}.target.layer_{begin}.{operation}.official_target_attention"
                );
                attention.push(OfficialTargetAttentionTpWorklet::build(
                    name,
                    OfficialTargetAttentionTpWorklet::resolve_config(&config),
                    bridge,
                )?);
            }
            layers.push(LayerGroup {
                range: begin..end,
                attention,
            });
            begin = end;
        }
        let head = OfficialVerifyHeadTpWorklet::build(
            &format!("{rank_name}.target"),
            &OfficialVerifyHeadTpConfig {
                gpu,
                backends: &[BACKEND],
                rank,
                stack,
                max_requests: max_batch,
                hidden_size: model.hidden_size,
                vocab_size: model.vocab_size,
                verify_width: width,
            },
            bridge,
        )?;
        let build_draft = |path: &str| {
            OfficialDsparkWorklet::build(
                format!("{rank_name}.draft.{path}"),
                &OfficialDsparkWorkletConfig {
                    backends: vec![BACKEND],
                    gpu_name: gpu.into(),
                    path: path.into(),
                    rank,
                    draft_rows: draft.block_size,
                    draft_layers: draft.num_hidden_layers,
                    sliding_window: draft.sliding_window,
                    hidden_size: draft.hidden_size,
                    intermediate_size: draft.intermediate_size,
                    num_attention_heads: draft.num_attention_heads,
                    num_key_value_heads: draft.num_key_value_heads,
                    head_dim: draft.head_dim,
                    markov_rank: draft.markov_rank,
                    feature_layers: draft.num_aux_layers,
                    vocab_size: draft.vocab_size,
                },
                bridge,
            )
        };
        Ok(Self {
            layers,
            ffn,
            head,
            single_draft: build_draft(if single { "dcp8" } else { "tp7_paged" })?,
            batch_draft: if max_batch > 1 {
                Some(build_draft("tp7_batch")?)
            } else {
                None
            },
        })
    }

    fn compile(&self, stack: OfficialStack, b: &mut CostTreeBuilder) -> CostNode {
        let mut steps = Vec::new();
        if stack == OfficialStack::Tp7Batch {
            steps.push(self.single_draft.compile(b));
            if let Some(draft) = &self.batch_draft {
                steps.push(draft.compile(b));
            }
        }
        steps.push(self.head.target_input.compile(b));
        for group in &self.layers {
            let mut halves: Vec<_> = group.attention.iter().map(|role| role.compile(b)).collect();
            halves.push(self.ffn.compile_layers(group.range.clone(), b));
            steps.push(CostNode::Scale {
                n: group.range.end - group.range.start,
                child: Box::new(CostNode::Sum(halves)),
            });
        }
        steps.push(self.head.verify.compile(b));
        if stack == OfficialStack::Dcp8 {
            steps.push(self.single_draft.compile(b));
        }
        CostNode::Sum(steps)
    }

    fn eval(
        &self,
        stack: OfficialStack,
        attention: &OfficialTargetAttentionKernelInput,
        layer_demand: &[u32],
        input: &OfficialDsparkWorkletInput,
        ev: &mut Evaluator,
    ) {
        let batch = input.histories.len() as u32;
        if stack == OfficialStack::Tp7Batch {
            // One request runs the paged single-request draft graph, more the
            // batched one; the other's launches cost nothing this step.
            let empty = OfficialDsparkWorkletInput::default();
            self.single_draft
                .eval(if batch == 1 { input } else { &empty }, ev);
            if let Some(draft) = &self.batch_draft {
                draft.eval(if batch > 1 { input } else { &empty }, ev);
            }
        }
        self.head.target_input.eval(batch, ev);
        let ffn_history = if stack == OfficialStack::Dcp8 {
            attention.histories[0]
        } else {
            0
        };
        for group in &self.layers {
            for role in &group.attention {
                role.eval(attention, ev);
            }
            self.ffn
                .eval_layers(batch, ffn_history, layer_demand, group.range.clone(), ev);
        }
        self.head.verify.eval(batch, ev);
        if stack == OfficialStack::Dcp8 {
            self.single_draft.eval(input, ev);
        }
    }
}

pub struct OfficialModel {
    routing: OfficialFfnRouting,
    ranks: Vec<RankGraph>,
    plan: Plan,
    width: u32,
    kv_layout: KvCacheLayout,
    weights: WeightLayout,
    manifest: CostManifest,
    flat: Vec<FlatCostNode>,
    slots: usize,
}

pub fn build(
    name: &str,
    gpu: &str,
    target: &Path,
    draft: &Path,
    plan: Plan,
    draft_tokens: u32,
    bridge: &PerfApiBridge,
) -> Result<OfficialModel> {
    let cfg = ModelConfig::read(target, draft, plan, draft_tokens)?;
    let ranks = (0..RANKS)
        .map(|rank| RankGraph::build(name, &cfg, gpu, rank, bridge))
        .collect::<Result<Vec<_>>>()?;
    let mut b = CostTreeBuilder::new();
    let children = ranks
        .iter()
        .map(|rank| rank.compile(cfg.plan.stack, &mut b))
        .collect();
    let tree = b.finish(CostNode::Max {
        overlap: 1.0,
        children,
    });
    let planned_slots = if cfg.plan.stack == OfficialStack::Dcp8 {
        1
    } else {
        cfg.plan.max_requests.max(2)
    };
    let kv_layout = kv::layout(
        &cfg.target,
        &cfg.draft,
        cfg.plan.stack,
        cfg.plan.pool_pages,
        planned_slots,
    );
    kv_layout.check_placement(RANKS as u16)?;
    kv_layout.validate()?;
    let weights = weights::layout(&cfg.target, &cfg.draft, cfg.plan.stack);
    weights.check_placement()?;
    Ok(OfficialModel {
        weights,
        routing: cfg.routing,
        ranks,
        plan: cfg.plan,
        width: draft_tokens + 1,
        kv_layout,
        slots: tree.n_slots(),
        manifest: tree.manifest(),
        flat: tree.flatten(),
    })
}

impl OfficialModel {
    fn eval(
        &self,
        batch: &SpeculativeArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: Option<&mut Vec<SlotInput>>,
    ) -> LeafMetrics {
        let requests = graph_requests(&batch.groups[0]);
        let attention = OfficialTargetAttentionKernelInput {
            histories: requests.iter().map(|r| r.history).collect(),
        };
        let accepted: Vec<_> = requests.iter().map(|r| r.committed).collect();
        let previous: Vec<_> = requests.iter().map(|r| r.previous_commit).collect();
        let input = OfficialDsparkWorkletInput {
            histories: &attention.histories,
            previous_accept: &previous,
            accepted: &accepted,
        };
        slots.resize(self.slots, LeafMetrics::ZERO);
        let mut ev = match inputs {
            Some(log) => {
                log.clear();
                Evaluator::with_inputs(slots, log)
            }
            None => Evaluator::new(slots),
        };
        let layer_demand = self.routing.demand(attention.histories.len());
        for rank in &self.ranks {
            rank.eval(self.plan.stack, &attention, layer_demand, &input, &mut ev);
        }
        assert_eq!(ev.filled(), self.slots);
        CostTree::aggregate(&self.flat, slots, scratch)
    }
}

/// One request of the captured verify graph this step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GraphRequest {
    /// Committed target history before the first verify row.
    pub(crate) history: u32,
    /// Rows this verify commits (the target token plus accepted drafts).
    pub(crate) committed: u32,
    /// Rows the TP7 draft commit launch folds in at the start of the step.
    pub(crate) previous_commit: u32,
}

/// The graph's requests: each resident decode at its history, and each
/// one-token append after a resident prefix (a request's first step) at that
/// prefix with one committed row and nothing earlier to fold in.
///
/// The TP7 draft graph's commit launch folds in the rows the previous step
/// committed. The speculative contract carries this step's commits only, so
/// a resident decode's previous commit is taken as its current one: the same
/// per-request acceptance draws, one step apart.
pub(crate) fn graph_requests(group: &SpeculativeArchGroupInput) -> Vec<GraphRequest> {
    let appends = group
        .prefill_chunk_pairs
        .iter()
        .map(|&(prefix, _)| GraphRequest {
            history: prefix,
            committed: 1,
            previous_commit: 0,
        });
    let decodes = group.decode_requests.iter().map(|r| GraphRequest {
        history: r.kv_len - r.query_len,
        committed: r.committed_rows,
        previous_commit: r.committed_rows,
    });
    appends.chain(decodes).collect()
}

impl SpeculativeUnifiedModel for OfficialModel {
    fn check_input(&self, batch: &SpeculativeArchInput) -> Result<(), String> {
        let [g] = batch.groups.as_slice() else {
            return Err("an official MSA plan is one eight-rank group".into());
        };
        if batch.draft_tokens + 1 != self.width {
            return Err(format!(
                "the graph verifies {} rows per request, not {}",
                self.width,
                batch.draft_tokens + 1
            ));
        }
        if let Some(&(prefix, append)) = g
            .prefill_chunk_pairs
            .iter()
            .find(|&&(prefix, append)| !runs_as_decode(prefix, append))
        {
            return Err(format!(
                "the decode graph runs no prefill chunk ({prefix} + {append}); only the \
                 one-token append after a resident prefix"
            ));
        }
        let requests = g.request_count();
        if requests == 0 || requests > self.plan.max_requests {
            return Err(format!(
                "{requests} requests in a graph captured for 1..={}",
                self.plan.max_requests
            ));
        }
        for r in &g.decode_requests {
            if !(1..=self.width).contains(&r.query_len)
                || r.kv_len <= r.query_len
                || !(1..=r.query_len).contains(&r.committed_rows)
            {
                return Err(format!("invalid verify row {r:?}"));
            }
        }
        if let Some(r) = graph_requests(g)
            .iter()
            .find(|r| r.history > self.plan.max_context)
        {
            return Err(format!(
                "history {} exceeds the plan's {}-token context",
                r.history, self.plan.max_context
            ));
        }
        Ok(())
    }
    fn eval_speculative_iter(
        &self,
        b: &SpeculativeArchInput,
        s: &mut Vec<LeafMetrics>,
        tmp: &mut Vec<LeafMetrics>,
    ) -> LeafMetrics {
        self.eval(b, s, tmp, None)
    }
    fn eval_speculative_iter_with_inputs(
        &self,
        b: &SpeculativeArchInput,
        s: &mut Vec<LeafMetrics>,
        tmp: &mut Vec<LeafMetrics>,
        i: &mut Vec<SlotInput>,
    ) -> LeafMetrics {
        self.eval(b, s, tmp, Some(i))
    }
    fn cost_log_manifest(&self) -> CostManifest {
        self.manifest.clone()
    }
    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_layout.clone()
    }
    fn weight_layout(&self) -> Option<WeightLayout> {
        Some(self.weights.clone())
    }
    fn max_model_len(&self) -> u32 {
        self.plan.max_context
    }
    fn gpus_per_replica(&self) -> u16 {
        RANKS as u16
    }
    fn max_running_requests(&self) -> Option<u32> {
        Some(self.plan.max_requests)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::contract::SpeculativeDecodeInput;

    fn root() -> &'static Path {
        Path::new(env!("CARGO_MANIFEST_DIR"))
    }

    fn model(stack: OfficialStack, max_requests: u32) -> OfficialModel {
        let single = stack == OfficialStack::Dcp8;
        let plan = Plan {
            stack,
            max_context: 1_048_576,
            max_requests,
            pool_pages: (!single).then_some(5125),
            router_bias: (!single).then_some(0.0),
            request_block_popularity_file: Some(root().join(format!(
                "model/expert_popularity/minimax_m4_official_{}.request_blocks.json",
                stack.name()
            ))),
        };
        build(
            "main",
            "B300-SXM-288GB",
            &root().join("model/config/minimax_m4.json"),
            &root().join("model/config/minimax_m4_dspark.json"),
            plan,
            7,
            &PerfApiBridge::structure_only(),
        )
        .unwrap()
    }

    /// One-token appends at `appends` and full verify rows at `(history, committed)`.
    fn batch(appends: &[u32], decodes: &[(u32, u32)]) -> SpeculativeArchInput {
        let group = SpeculativeArchGroupInput {
            batch_tokens: appends.len() as u32 + 8 * decodes.len() as u32,
            prefill_tokens: appends.len() as u32,
            decode_tokens: 8 * decodes.len() as u32,
            prefill_chunk_pairs: appends.iter().map(|&p| (p, 1)).collect(),
            decode_requests: decodes
                .iter()
                .map(|&(history, committed_rows)| SpeculativeDecodeInput {
                    kv_len: history + 8,
                    query_len: 8,
                    committed_rows,
                })
                .collect(),
            total_kv_len: decodes.iter().map(|d| d.0).sum(),
        };
        SpeculativeArchInput {
            draft_tokens: 7,
            groups: vec![group],
            tokens_per_source_rank: Vec::new(),
            dsa_cp: Vec::new(),
        }
    }

    fn inputs(model: &OfficialModel, batch: &SpeculativeArchInput) -> Vec<(String, SlotInput)> {
        model.check_input(batch).unwrap();
        let (mut slots, mut scratch, mut inputs) = (Vec::new(), Vec::new(), Vec::new());
        model.eval_speculative_iter_with_inputs(batch, &mut slots, &mut scratch, &mut inputs);
        let names = model.cost_log_manifest().slots.into_iter().map(|s| s.name);
        assert_eq!(slots.len(), inputs.len());
        names.zip(inputs).collect()
    }

    #[test]
    fn a_requests_first_step_is_the_graph_at_its_resident_prefix() {
        let b = batch(&[900], &[(5000, 3)]);
        assert_eq!(
            graph_requests(&b.groups[0]),
            [
                GraphRequest {
                    history: 900,
                    committed: 1,
                    previous_commit: 0,
                },
                GraphRequest {
                    history: 5000,
                    committed: 3,
                    previous_commit: 3,
                },
            ]
        );
    }

    /// DCP8: every rank runs the same launches, all at the one request's
    /// history; its commit launch folds in this step's rows.
    #[test]
    fn dcp8_prices_eight_equal_ranks_at_the_requests_history() {
        let dcp = model(OfficialStack::Dcp8, 1);
        assert_eq!((dcp.gpus_per_replica(), dcp.num_attn_shards()), (8, 8));
        assert_eq!(dcp.max_running_requests(), Some(1));
        let logged = inputs(&dcp, &batch(&[], &[(40_000, 5)]));
        assert_eq!(logged.len() % 8, 0);
        let mut attention = 0;
        for (name, input) in &logged {
            match input {
                SlotInput::OfficialTargetAttention(i) => {
                    attention += 1;
                    assert_eq!(i.histories, [40_000]);
                }
                SlotInput::OfficialMoeLayers(i) => {
                    assert_eq!((i.batch_size, i.history_tokens), (1, 40_000));
                }
                SlotInput::OfficialDspark(i) if name.ends_with(".commit.official_dspark") => {
                    assert_eq!(i.work_per_request, 5.0);
                }
                _ => {}
            }
        }
        assert!(attention > 0);
        let first = inputs(&dcp, &batch(&[40_000], &[]));
        assert_eq!(first.len(), logged.len());
        assert!(first.iter().any(|(name, input)| matches!(
            input,
            SlotInput::OfficialDspark(i)
                if name.ends_with(".commit.official_dspark") && i.work_per_request == 1.0
        )));
    }

    /// TP7: one request drafts on the paged graph and several on the batched
    /// one; every target launch sees the whole batch, whose expert unions
    /// come from the request-block file.
    #[test]
    fn tp7_switches_the_draft_graph_and_the_expert_union_with_the_batch() {
        let tp7 = model(OfficialStack::Tp7Batch, 64);
        assert_eq!(tp7.max_running_requests(), Some(64));
        assert_eq!(tp7.kv_cache_layout().pool_blocks, Some(5125));
        let drafted = |logged: &[(String, SlotInput)], path: &str| {
            logged
                .iter()
                .filter(|(name, _)| name.contains(path))
                .map(|(_, input)| match input {
                    SlotInput::OfficialDspark(i) => i.batch_size,
                    _ => panic!("draft slot"),
                })
                .max()
                .unwrap()
        };
        let distinct = |logged: &[(String, SlotInput)]| {
            logged
                .iter()
                .find_map(|(_, input)| match input {
                    SlotInput::OfficialMoeLayers(i) if i.first_layer >= 4 => {
                        assert_eq!(i.history_tokens, 0);
                        Some(i.distinct_experts_by_layer[0])
                    }
                    _ => None,
                })
                .unwrap()
        };
        let one = inputs(&tp7, &batch(&[], &[(3000, 4)]));
        assert_eq!(drafted(&one, ".tp7_paged."), 1);
        assert_eq!(drafted(&one, ".tp7_batch."), 0);
        let three = inputs(&tp7, &batch(&[700], &[(3000, 4), (90_000, 8)]));
        assert_eq!(drafted(&three, ".tp7_paged."), 0);
        assert_eq!(drafted(&three, ".tp7_batch."), 3);
        assert!(distinct(&three) > distinct(&one));
        assert!(three.iter().any(|(_, input)| matches!(
            input,
            SlotInput::OfficialTargetAttention(i) if i.histories == [700, 3000, 90_000]
        )));
    }

    #[test]
    fn a_plan_refuses_prefills_and_more_requests_than_it_captured() {
        let tp7 = model(OfficialStack::Tp7Batch, 4);
        assert!(tp7.check_input(&batch(&[9], &[(5, 1); 3])).is_ok());
        assert!(tp7.check_input(&batch(&[9], &[(5, 1); 4])).is_err());
        assert!(tp7.check_input(&batch(&[], &[])).is_err());
        assert!(tp7.check_input(&batch(&[0], &[])).is_err());
        assert!(tp7.check_input(&batch(&[], &[(1_048_577, 1)])).is_err());
        let mut prefill = batch(&[], &[(5, 1)]);
        prefill.groups[0].prefill_chunk_pairs.push((100, 64));
        assert!(tp7
            .check_input(&prefill)
            .unwrap_err()
            .contains("no prefill"));
        let mut wrong_width = batch(&[], &[(5, 1)]);
        wrong_width.draft_tokens = 5;
        assert!(tp7.check_input(&wrong_width).is_err());
    }
}
