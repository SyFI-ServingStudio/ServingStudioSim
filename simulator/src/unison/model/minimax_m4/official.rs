//! MiniMax 官方（MSA）的两张 decode 图，一台八卡机，对应原 arch 的 `minimax_m4_official`：
//!
//! - DCP8：一个请求，target 的 K 和 index key 按序列切到八个 rank；draft 在 verify 之后跑；
//! - TP7-batch：最多 max_requests 个请求，rank 0 只做 index，rank 1..8 做 attention；draft 在 verify 之前跑，一个请求和多个请求走
//!   两张不同的 draft 图。
//!
//! 每个 rank 跑自己的整张图，墙钟是最慢的 rank：rank 区域盖住全部层，所以层不写成 `dsl::in_layer`，连续相同的层用 [`op::repeat`]。
//! 发射的种类和顺序、config、规则都照搬原 arch；读配置、KV 和权重的布局直接用它的函数。

pub mod config;
pub mod kv;
pub mod routing;
pub mod target_attention;
pub mod weights;

use std::ops::Range;

use anyhow::Result;

use crate::contract::{SpeculativeArchInput, SpeculativeUnifiedModel, runs_as_decode};
use crate::contract::kv_layout::KvCacheLayout;
use crate::unison::model::minimax_m4::official::config::{BACKEND, ModelConfig, OfficialStack, PAGE_TOKENS, Plan, RANKS, graph_requests};
use crate::contract::weight_layout::WeightLayout;
use crate::timing::bridge::DType;
use crate::timing::kernels::official_target_attention::TP7_BATCH_SEGMENTS;
use crate::timing::kernels::{
    OfficialDsparkKernelConfig, OfficialDsparkSpec, OfficialTargetAttentionKernelConfig, OfficialTargetAttentionSpec, OfficialTargetMoeKernelConfig,
    OfficialTargetMoeSpec, OfficialVerifyHeadKernelConfig, OfficialVerifyHeadSpec,
};
use crate::timing::{BackendDefaults, CostManifest, Dim, LeafMetrics, PerfApiBridge, SlotInput};
use crate::unison::batch::{BatchPredicate, DecodeRequest, IterationBatch, RowCountSource};
use crate::unison::compile::{CompiledProgram, LayerFolding};
use crate::unison::dsl::{self, program, Approximation, Extent, NewOutput, Tensor};
use crate::unison::op;
use crate::unison::op::official_decode_graph::{official_dspark, official_target_attention, official_target_moe, official_verify_head, CapturedSegment, OfficialMoeLayers};
use crate::unison::model::minimax_m4::official::target_attention::{
    OfficialTargetAttentionTpWorklet, OfficialTargetAttentionTpWorkletConfig, official_target_ia_roles,
};

// ───────────────────────── 引擎规则 ─────────────────────────

/// 两张 draft 图各自的批次：这一步不走的那张没有请求。
const SINGLE_REQUEST_DRAFT: &str = "single_request_draft";
const BATCHED_DRAFT: &str = "batched_draft";
/// draft 批次里：commit 退役的行、窗口裁过的上下文，都是全部请求之和。
const RETIRED_ROWS: RowCountSource = RowCountSource::Named("retired_rows");
const DRAFT_CONTEXT: RowCountSource = RowCountSource::Named("draft_context");
/// Row counts the batches built here give (some only the named batch they are counted on).
const PROVIDED_ROW_COUNTS: &[RowCountSource] = &[
    RETIRED_ROWS, DRAFT_CONTEXT,
];

struct BatchRules {
    stack: OfficialStack,
    max_context: u32,
    max_requests: u32,
    verify_rows: u32,
    draft_rows: u32,
    /// draft 的滑窗里除去它自己的行。
    draft_context_limit: u32,
}

impl BatchRules {
    /// 拒绝的输入与原 arch 的 `check_input` 相同。批次里每个请求的 kv_len 是这一步之前已有的上下文。
    fn iteration(&self, input: &SpeculativeArchInput) -> Result<IterationBatch, String> {
        let [group] = input.groups.as_slice() else {
            return Err("an official MSA plan is one eight-rank group".into());
        };
        if input.draft_tokens + 1 != self.verify_rows {
            return Err(format!("the graph verifies {} rows per request, not {}", self.verify_rows, input.draft_tokens + 1));
        }
        if let Some(&(prefix, append)) = group.prefill_chunk_pairs.iter().find(|&&(prefix, append)| !runs_as_decode(prefix, append)) {
            return Err(format!("the decode graph runs no prefill chunk ({prefix} + {append}); only the one-token append after a resident prefix"));
        }
        let request_count = group.request_count();
        if request_count == 0 || request_count > self.max_requests {
            return Err(format!("{request_count} requests in a graph captured for 1..={}", self.max_requests));
        }
        for request in &group.decode_requests {
            if !(1..=self.verify_rows).contains(&request.query_len) || request.kv_len <= request.query_len || !(1..=request.query_len).contains(&request.committed_rows) {
                return Err(format!("invalid verify row {request:?}"));
            }
        }
        let requests = graph_requests(group);
        if let Some(request) = requests.iter().find(|request| request.history > self.max_context) {
            return Err(format!("history {} exceeds the plan's {}-token context", request.history, self.max_context));
        }
        // DCP8 的 draft 在 verify 之后跑，看到的是这一步刚接受的行；TP7 的在之前跑，看到的是上一步的。
        let after_verify = self.stack == OfficialStack::Dcp8;
        let retired_rows = requests.iter().map(|request| if after_verify { request.committed } else { request.previous_commit }).sum();
        let draft_context = requests.iter()
            .map(|request| (request.history.saturating_add(if after_verify { request.committed } else { 0 })).min(self.draft_context_limit)).sum();
        let draft_batch = |runs: bool| {
            let requests = if runs { request_count } else { 0 };
            let rows = requests * self.draft_rows;
            IterationBatch { token_count: rows, padded_token_count: rows, request_count: requests, ..IterationBatch::default() }
                .with_row_count("retired_rows", if runs { retired_rows } else { 0 })
                .with_row_count("draft_context", if runs { draft_context } else { 0 })
        };
        let rows = request_count * self.verify_rows;
        let batch = IterationBatch {
            token_count: rows,
            padded_token_count: rows,
            request_count,
            decode_requests: requests.iter().map(|request| DecodeRequest { kv_len: request.history, query_len: self.verify_rows, committed_rows: request.committed }).collect(),
            ..IterationBatch::default()
        };
        Ok(batch.with_named_batch(SINGLE_REQUEST_DRAFT, draft_batch(request_count == 1)).with_named_batch(BATCHED_DRAFT, draft_batch(request_count > 1)))
    }
}

// ───────────────────────── 网络 ─────────────────────────

/// 一段 hidden states 或 token id：[批次的行, width]。token id 是 int64，两个 4 字节的列。
fn rows_of(width: Dim) -> Vec<Extent> {
    vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(width)]
}

fn token_ids() -> Vec<Extent> {
    rows_of(Dim::lit(2))
}

/// 一个 rank 上的整张图。
struct RankGraph<'a> {
    config: &'a ModelConfig,
    rank: u32,
}

impl RankGraph<'_> {
    fn is_dcp(&self) -> bool {
        self.config.plan.stack == OfficialStack::Dcp8
    }

    fn hidden_size(&self) -> Dim {
        Dim::param("hidden", self.config.target.hidden_size)
    }

    fn forward(&self) {
        let vocab_shard = Dim::param("vocab", self.config.target.vocab_size) / Dim::param("ranks", RANKS);
        let request_tokens = dsl::input_port("request_tokens", token_ids(), DType::Fp32, false);
        let proposals = if self.is_dcp() { vec![] } else { self.draft_before_verify() };
        let hidden = self.embed(request_tokens, proposals);
        // indexer 给每行选的块；TP7 里由 rank 0 的发射送到各 attention rank。
        let selected_blocks = dsl::uninitialized_activation("selected_blocks", rows_of(Dim::lit(self.config.target.sparse_topk_blocks)), DType::Fp32, false);
        for layers in self.layer_groups() {
            op::repeat(&format!("layers_{}_{}", layers.start, layers.end), layers.end - layers.start, || self.decoder_layers(layers.clone(), hidden, selected_blocks));
        }
        let normed = self.head("head_norm", 1, vec![hidden], rows_of(self.hidden_size()), DType::Bf16);
        let logits = self.head("score", 1, vec![normed], rows_of(vocab_shard), DType::Bf16);
        let mut tokens = self.head("head_finish_pdl", 1, vec![logits], token_ids(), DType::Fp32);
        if self.is_dcp() {
            tokens = self.head("advance_emit_next_anchor", 1, vec![tokens], token_ids(), DType::Fp32);
            // 唯一的请求这一步接受的行，是它的验证行里开头的几行。
            let next = dsl::on_batch(SINGLE_REQUEST_DRAFT, || self.draft("dcp8", dsl::view_leading_rows(hidden, RETIRED_ROWS, "dcp8.accepted_hidden")));
            dsl::output_port(&format!("rank{}.draft_tokens", self.rank), vec![next]);
        }
        dsl::output_port(&format!("rank{}.tokens", self.rank), vec![tokens]);
    }

    /// TP7：一个请求走分页的单请求 draft 图，多个走批量图；这一步不走的那张写零。
    fn draft_before_verify(&self) -> Vec<Tensor> {
        let has_requests = BatchPredicate::row_count_at_most(RowCountSource::Requests, 0).negated();
        let mut graphs = vec![(SINGLE_REQUEST_DRAFT, "tp7_paged")];
        if self.config.plan.max_requests > 1 {
            graphs.push((BATCHED_DRAFT, "tp7_batch"));
        }
        graphs.into_iter()
            .map(|(batch, path)| {
                dsl::on_batch(batch, || {
                    let accepted_hidden = dsl::input_port(&format!("{path}.accepted_hidden"), rows_of(self.hidden_size()), DType::Bf16, false);
                    dsl::when(&has_requests, || self.draft(path, accepted_hidden))
                })
            })
            .collect()
    }

    /// verify 的输入：把 draft 的 token 拼进来，查 embedding。
    fn embed(&self, request_tokens: Tensor, proposals: Vec<Tensor>) -> Tensor {
        let hidden = rows_of(self.hidden_size());
        if self.is_dcp() {
            let accepted = self.head("inject_acceptance", 1, vec![request_tokens], token_ids(), DType::Fp32);
            return self.head("embedding_gather", 1, vec![accepted], hidden, DType::Bf16);
        }
        let mut drafted = proposals[0];
        if let Some(&batched_draft) = proposals.get(1) {
            // 只有批量图有 gather_tokens；一个请求时直接读单请求图选的 token。
            let batched = BatchPredicate::row_count_at_most(RowCountSource::Requests, 1).negated();
            let gathered = dsl::when(&batched, || self.head("gather_tokens", 2, vec![request_tokens, batched_draft], token_ids(), DType::Fp32));
            let paged = dsl::when(&batched.negated(), || op::approximate_view("paged_tokens", drafted, token_ids(), DType::Fp32,
                Approximation::Undefined("the paged graph's picks, one row fewer than the verify rows: the first row is the request's own token")));
            drafted = dsl::select(&batched, gathered, paged, "drafted_tokens");
        }
        self.head("gather_embeddings", 1, vec![request_tokens, drafted], hidden, DType::Bf16)
    }

    /// verify head 的一次发射。`first_request_count` 是第一份捕获从几个请求开始。
    fn head(&self, role: &str, first_request_count: u32, reads: Vec<Tensor>, output: Vec<Extent>, dtype: DType) -> Tensor {
        let (model, max_requests) = (&self.config.target, self.config.plan.max_requests);
        let segments = TP7_BATCH_SEGMENTS.iter()
            .filter(|&&(first, _)| first >= first_request_count && first <= max_requests)
            .map(|&(first, last)| {
                let last = last.min(max_requests);
                let operation = match role {
                    "score" if first == 1 => "head_persistent",
                    "score" => "head_gemm",
                    other => other,
                };
                let config = OfficialVerifyHeadKernelConfig {
                    backends: Vec::new(),
                    gpu_name: dsl::gpu_name(),
                    stack: self.config.plan.stack.name().into(),
                    operation: operation.into(),
                    rank: self.rank,
                    min_batch_size: first,
                    max_batch_size: last,
                    graph_capacity: last,
                    verify_width: self.verify_rows(),
                    hidden_size: model.hidden_size,
                    vocab_size: model.vocab_size,
                };
                CapturedSegment { min_requests: first, max_requests: last, config }
            })
            .collect();
        official_verify_head(role, segments, reads, NewOutput { name: format!("{role}.output"), shape: output, dtype })
    }

    fn verify_rows(&self) -> u32 {
        self.config.draft.block_size + 1
    }

    fn attention_roles(&self, layer: u32) -> &'static [&'static str] {
        official_target_ia_roles(self.config.plan.stack.name(), self.rank, layer, self.config.target.num_hidden_layers, self.config.lookahead)
    }

    /// 连续的、发射相同的层；最后一层的 FFN 不同，单独一组。
    fn layer_groups(&self) -> Vec<Range<u32>> {
        let model = &self.config.target;
        let kind = |layer: u32| (layer < model.first_k_dense_replace, layer + 1 == model.num_hidden_layers, self.attention_roles(layer));
        let mut groups: Vec<Range<u32>> = Vec::new();
        for layer in 0..model.num_hidden_layers {
            match groups.last_mut() {
                Some(group) if kind(group.start) == kind(layer) => group.end = layer + 1,
                _ => groups.push(layer..layer + 1),
            }
        }
        groups
    }

    /// 一层：先 attention / indexer 的几次发射，再 FFN。
    fn decoder_layers(&self, layers: Range<u32>, hidden: Tensor, selected_blocks: Tensor) {
        for role in self.attention_roles(layers.start) {
            official_target_attention(role, self.attention_segments(role), hidden, selected_blocks);
        }
        self.ffn(layers, hidden);
    }

    fn attention_segments(&self, operation: &str) -> Vec<CapturedSegment<OfficialTargetAttentionKernelConfig>> {
        let (model, plan) = (&self.config.target, &self.config.plan);
        let config = OfficialTargetAttentionTpWorkletConfig {
            gpu_name: dsl::gpu_name(),
            backends: Vec::new(),
            stack: plan.stack.name().into(),
            operation: operation.into(),
            rank: self.rank,
            max_requests: plan.max_requests,
            max_context_len: self.config.positions,
            // 计划限制已提交的上下文；L1 的范围还要含验证行。
            deployment_max_context_len: Some(plan.max_context.saturating_add(self.verify_rows()).min(self.config.positions)),
            verify_width: self.verify_rows(),
            block_size: model.sparse_block_size,
            top_k_blocks: model.sparse_topk_blocks,
            page_tokens: PAGE_TOKENS,
            pool_pages: plan.pool_pages,
        };
        OfficialTargetAttentionTpWorklet::resolve_config(&config).variants.into_iter()
            .map(|config| CapturedSegment { min_requests: config.min_batch_size, max_requests: config.max_batch_size, config })
            .collect()
    }

    fn ffn(&self, layers: Range<u32>, hidden: Tensor) {
        let (model, plan) = (&self.config.target, &self.config.plan);
        let stack = plan.stack.name();
        let weight_format = if layers.start < model.first_k_dense_replace { DType::Mxfp8E4m3 } else { DType::Nvfp4E2m1 };
        let tail = layers.end == model.num_hidden_layers;
        let rank_role = match (plan.stack, self.rank) {
            (OfficialStack::Dcp8, _) => "all",
            (OfficialStack::Tp7Batch, 0) => "index",
            (OfficialStack::Tp7Batch, _) => "attention",
        };
        let config = OfficialTargetMoeKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            hidden_size: model.hidden_size.into(),
            intermediate_size: model.moe_intermediate_size.into(),
            num_experts: model.n_routed_experts.into(),
            top_k: model.num_experts_per_tok,
            input_dtype: DType::Bf16,
            weight_format,
            stack: stack.into(),
            rank_role: rank_role.into(),
            tail,
            routing_grid: self.config.routing.grid(stack, weight_format, tail).expect("build 已检查过测量网格"),
        };
        let range = layers.start as usize..layers.end as usize;
        let distinct_experts = (1..=plan.max_requests as usize).map(|requests| self.config.routing.demand(requests)[range.clone()].to_vec()).collect();
        official_target_moe("ffn", config, OfficialMoeLayers { first_layer: layers.start, distinct_experts, depends_on_history: self.is_dcp() }, hidden);
    }

    /// 一张 draft 图：把接受的行提交进 draft 的 KV，几层 block，Markov head。`path` 是哪张图。
    fn draft(&self, path: &str, accepted_hidden: Tensor) -> Tensor {
        let draft = &self.config.draft;
        let launch = |name: &str, role: &str, work: Option<RowCountSource>, rows: Tensor, output: Vec<Extent>| {
            let config = OfficialDsparkKernelConfig {
                backends: Vec::new(),
                gpu_name: dsl::gpu_name(),
                path: path.into(),
                role: role.into(),
                rank: self.rank,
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
            };
            official_dspark(&format!("{path}.{name}"), config, work, rows, output)
        };
        let hidden = || rows_of(self.hidden_size());
        let mut rows = launch("commit", "commit", Some(RETIRED_ROWS), accepted_hidden, hidden());
        for layer in 0..draft.num_hidden_layers {
            // 批量图一层一次发射；单请求图 attention 和 FFN 分开。
            let (attention, ffn) = if path == "tp7_batch" { ("layer", None) } else { ("attention", Some("ffn")) };
            let attention_role = if layer == 0 { format!("{attention}_first") } else { attention.to_string() };
            rows = launch(&format!("layer_{layer}.{attention}"), &attention_role, Some(DRAFT_CONTEXT), rows, hidden());
            if let Some(ffn) = ffn {
                rows = launch(&format!("layer_{layer}.{ffn}"), ffn, None, rows, hidden());
            }
        }
        launch("markov_head", "markov_head", None, rows, token_ids())
    }
}

struct OfficialGraph<'a> {
    config: &'a ModelConfig,
}

impl OfficialGraph<'_> {
    #[program("forward")]
    fn forward(&self) {
        dsl::per_rank(RANKS, |rank| RankGraph { config: self.config, rank }.forward());
    }
}

// ───────────────────────── 部署 ─────────────────────────

pub struct UnisonOfficialModel {
    rules: BatchRules,
    kv_cache_layout: KvCacheLayout,
    weights: WeightLayout,
    forward: CompiledProgram,
}

/// 参数同原 arch 的 `minimax_m4_official::build`。
pub fn build(name: &str, gpu_name: &str, target: &std::path::Path, draft: &std::path::Path, plan: Plan, draft_tokens: u32, bridge: &PerfApiBridge) -> Result<UnisonOfficialModel> {
    let config = ModelConfig::read(target, draft, plan, draft_tokens)?;
    let stack = config.plan.stack;
    for (weight_format, tail) in [(DType::Mxfp8E4m3, false), (DType::Nvfp4E2m1, false), (DType::Nvfp4E2m1, true)] {
        config.routing.grid(stack.name(), weight_format, tail)?;
    }
    let recording = dsl::record(gpu_name, || {
        dsl::provide_row_counts(PROVIDED_ROW_COUNTS);
        OfficialGraph { config: &config }.forward();
    });
    let backend_defaults = BackendDefaults::new()
        .kind::<OfficialTargetAttentionSpec>(&[BACKEND])
        .kind::<OfficialTargetMoeSpec>(&[BACKEND])
        .kind::<OfficialVerifyHeadSpec>(&[BACKEND])
        .kind::<OfficialDsparkSpec>(&[BACKEND]);
    // 图里没有 `in_layer` 的层，折叠方式不起作用。
    let forward = CompiledProgram::build(&recording, "forward", name, LayerFolding::AllIdentical, &backend_defaults, bridge)?;
    let planned_slots = if stack == OfficialStack::Dcp8 { 1 } else { config.plan.max_requests.max(2) };
    let kv_cache_layout = kv::layout(&config.target, &config.draft, stack, config.plan.pool_pages, planned_slots);
    kv_cache_layout.check_placement(RANKS as u16)?;
    kv_cache_layout.validate()?;
    let weights = weights::layout(&config.target, &config.draft, stack);
    weights.check_placement()?;
    let rules = BatchRules {
        stack,
        max_context: config.plan.max_context,
        max_requests: config.plan.max_requests,
        verify_rows: draft_tokens + 1,
        draft_rows: config.draft.block_size,
        draft_context_limit: config.draft.sliding_window - config.draft.block_size,
    };
    Ok(UnisonOfficialModel { rules, kv_cache_layout, weights, forward })
}

impl UnisonOfficialModel {
    pub fn forward_program(&self) -> &CompiledProgram {
        &self.forward
    }
}

impl SpeculativeUnifiedModel for UnisonOfficialModel {
    fn check_input(&self, batch: &SpeculativeArchInput) -> Result<(), String> {
        self.rules.iteration(batch).map(|_| ())
    }

    fn eval_speculative_iter(&self, batch: &SpeculativeArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>) -> LeafMetrics {
        self.forward.eval(&self.rules.iteration(batch).expect("invalid official MSA input"), slots, scratch)
    }

    fn eval_speculative_iter_with_inputs(&self, batch: &SpeculativeArchInput, slots: &mut Vec<LeafMetrics>, scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>) -> LeafMetrics {
        self.forward.eval_with_inputs(&self.rules.iteration(batch).expect("invalid official MSA input"), slots, scratch, inputs)
    }

    fn cost_log_manifest(&self) -> CostManifest {
        self.forward.manifest()
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }

    fn weight_layout(&self) -> Option<WeightLayout> {
        Some(self.weights.clone())
    }

    fn max_model_len(&self) -> u32 {
        self.rules.max_context
    }

    fn gpus_per_replica(&self) -> u16 {
        RANKS as u16
    }

    fn max_running_requests(&self) -> Option<u32> {
        Some(self.rules.max_requests)
    }
}
