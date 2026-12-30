//! The blocks of one SGLang forward: the mHC seams around a sub-layer, attention with its caches and index, and the MoE.

use kernel::bridge::DType;
use kernel::kernels::{PagedQueryRows, SwaVisibility};
use kernel::Dim;
use language::batch::{BatchPredicate, RowCountSource};
use language::dsl::{self, AsyncStream, Extent, Stash, Tensor};
use op::{
    self, CandidateBlockUse, CompressedEntry, CompressedKeys, DecodeIndexRequests, DenseTokenIndexer, ExpertRouting, ExpertWeights, GemmOutput, MhcCarriedMixes,
    MhcMixWeights, PagedIndexCache, PagedLatentAttention, RopeDirection, RopeHeads, SelectedKeys, StreamUpdate,
};
use kernel::expert_demand::ExpertDemand;

use super::Deployment;
use crate::rules::sglang::{candidate_tokens, FITS_CANDIDATES, GPUS, MULTI_STREAM_MAX_ROWS, PAGE_TOKENS, ROUTED_ROWS};

/// Rows of a launch in a graph, padding included.
pub const ROWS: RowCountSource = RowCountSource::PaddedTokens;
/// Rows of a launch that breaks out of the tail graph. Everywhere else the two are equal.
pub const LIVE_ROWS: RowCountSource = RowCountSource::Tokens;

/// The mHC mixes of a sub-layer (`use_stats_stream`, `models/deepseek_v4_mhc.py:333`).
const MIXES_STREAM: AsyncStream = AsyncStream::new("mhc_mixes");
const SHARED_EXPERT_STREAM: AsyncStream = AsyncStream::new("shared_expert");
const WINDOW_KV_STREAM: AsyncStream = AsyncStream::new("window_kv");

/// Marks a side-stream call where the engine runs it on the main stream instead.
const SERIAL: &str = ".serial";

/// Heads of the query and the output of FlashInfer's decode kernel for the draft (`_kernel_num_heads`), of which the rank's own come
/// first; the target's 16 need no padding.
const DRAFT_PADDED_HEADS: u32 = 64;
/// Window indices are allocated in multiples of this (`layers/attention/deepseek_v4_backend.py:4429`).
const WINDOW_INDEX_STEP: u32 = 64;
const MX_GROUP: u32 = 32;

/// Which forward a block runs in. The kernels, the streams and the rows differ, and calls are named after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pass {
    Draft,
    Verify,
    /// The rows of the prefill chunks.
    Prefill,
    /// A prefill's layers from the sliding-window replay on.
    Tail,
}

impl Pass {
    pub fn name(self, call: &str) -> String {
        let pass = match self {
            Pass::Draft => "draft",
            Pass::Verify => "verify",
            Pass::Prefill => "prefill",
            Pass::Tail => "tail",
        };
        format!("{pass}.{call}")
    }

    /// A captured decode graph, in which the engine uses its side streams. A prefill uses none: the tail graph is a breakable one, where
    /// the shared expert stays serial with this MoE backend (`models/deepseek_v2.py:1049`, `:1146`).
    pub fn is_decode(self) -> bool {
        matches!(self, Pass::Draft | Pass::Verify)
    }
}

/// A tensor of the graph's rows as a launch outside the graph reads it.
pub fn live(pass: Pass, value: Tensor, name: &str) -> Tensor {
    if pass == Pass::Tail { dsl::view_with_rows(value, LIVE_ROWS, &pass.name(name)) } else { value }
}

fn padded(pass: Pass, value: Tensor, name: &str) -> Tensor {
    if pass == Pass::Tail { dsl::view_with_rows(value, ROWS, &pass.name(name)) } else { value }
}

// ───────────────────────── Weights ─────────────────────────

fn weight(name: &str, shape: Vec<Dim>, dtype: DType) -> Tensor {
    dsl::parameter(&format!("{name}.weight"), shape, dtype)
}

impl Deployment {
    pub fn hidden(&self) -> Dim {
        Dim::param("hidden", self.model.hidden_size)
    }

    fn head_dim(&self) -> Dim {
        Dim::param("head_dim", self.model.head_dim)
    }

    fn local_heads(&self) -> Dim {
        Dim::param("heads", self.model.num_attention_heads) / GPUS
    }

    /// Heads in a row of the attention's query and output.
    fn stored_heads(&self, pass: Pass) -> Dim {
        if pass == Pass::Draft { Dim::lit(DRAFT_PADDED_HEADS) } else { self.local_heads() }
    }

    /// Most rows of a launch in `pass`.
    pub fn max_rows(&self, pass: Pass) -> u32 {
        match pass {
            Pass::Draft => self.engine.max_running_requests * self.engine.draft_tokens,
            Pass::Verify => self.engine.max_verify_rows(),
            Pass::Prefill | Pass::Tail => self.engine.max_prefill_rows(),
        }
    }

    pub fn norm_weight(&self, name: &str) -> Tensor {
        weight(name, vec![self.hidden()], DType::Bf16)
    }

    fn mix_weights(&self, prefix: &str) -> MhcMixWeights {
        MhcMixWeights::declare(prefix, &Dim::param("hc_mult", self.model.hc_mult), &self.hidden())
    }
}

/// The projection of a layer's query rank and window KV: one GEMM in the target (`models/deepseek_v4.py:2264`), two in the draft, whose KV
/// one runs on a side stream (`models/deepseek_v4_dspark.py:298`).
enum InputProjection {
    Fused(Tensor),
    Split { query: Tensor, key_value: Tensor },
}

/// A KV source: it compresses its rows into the latent cache and publishes their index keys.
struct SourceWeights {
    projection: Tensor,
    norm: Tensor,
    index_key: Tensor,
    index_key_norm: Tensor,
}

struct IndexWeights {
    query: Tensor,
    head_weights: Tensor,
    blocks: IndexBlocks,
}

/// What an index layer does with candidate blocks when a context is too long for them.
#[derive(Clone, Copy, PartialEq)]
enum IndexBlocks {
    /// A ratio-2 layer always scores all its keys.
    Never,
    Publishes,
    Reads,
}

pub struct Attention {
    compress_ratio: u32,
    pub norm: Tensor,
    mixes: MhcMixWeights,
    projection: InputProjection,
    query_norm: Tensor,
    pub window_norm: Tensor,
    query: Tensor,
    output_groups: Tensor,
    output: Tensor,
    source: Option<SourceWeights>,
    index: Option<IndexWeights>,
}

impl Attention {
    fn new(deployment: &Deployment, name: &str, compress_ratio: u32, projection: InputProjection, source: Option<SourceWeights>, index: Option<IndexWeights>) -> Self {
        let model = &deployment.model;
        let (q_lora, o_lora) = (Dim::param("q_lora", model.q_lora_rank), Dim::param("o_lora", model.o_lora_rank));
        let value_width = deployment.local_heads() * deployment.head_dim();
        let groups = Dim::param("o_groups", model.o_groups) / GPUS;
        let of = |local: &str, shape: Vec<Dim>, dtype: DType| weight(&format!("{name}.{local}"), shape, dtype);
        Attention {
            compress_ratio,
            norm: deployment.norm_weight(&format!("{name}.input_norm")),
            mixes: deployment.mix_weights(&format!("{name}.mhc")),
            projection,
            query_norm: of("q_norm", vec![q_lora.clone()], DType::Bf16),
            window_norm: of("kv_norm", vec![deployment.head_dim()], DType::Bf16),
            query: of("wq_b", vec![value_width.clone(), q_lora], DType::Fp8E4m3),
            output_groups: of("wo_a", vec![groups.clone(), o_lora.clone(), value_width / groups.clone()], DType::Bf16),
            output: of("wo_b", vec![deployment.hidden(), groups * o_lora], DType::Fp8E4m3),
            source,
            index,
        }
    }

    pub fn target(deployment: &Deployment, layer: u32) -> Self {
        let model = &deployment.model;
        let name = format!("layers.{layer}.attention");
        let compress_ratio = model.compress_ratios[layer as usize];
        let (hidden, head_dim) = (deployment.hidden(), deployment.head_dim());
        let (index_heads, index_dim) = (Dim::param("index_heads", model.index_num_heads), Dim::param("index_dim", model.index_head_dim));
        let of = |local: &str, shape: Vec<Dim>, dtype: DType| weight(&format!("{name}.{local}"), shape, dtype);
        let source = model.kv_source_layer_ids.contains(&layer).then(|| SourceWeights {
            // Ratio 2 also projects a score of each value.
            projection: of("compressor.wkv", vec![head_dim.clone() * compress_ratio, hidden.clone()], DType::Bf16),
            norm: of("compressor.norm", vec![head_dim.clone()], DType::Bf16),
            index_key: of("indexer.wk", vec![index_dim.clone(), head_dim.clone()], DType::Bf16),
            index_key_norm: of("indexer.k_norm", vec![index_dim.clone()], DType::Bf16),
        });
        let index = model.index_source_layer_ids.contains(&layer).then(|| IndexWeights {
            query: of("indexer.wq_b", vec![index_heads.clone() * index_dim, Dim::param("q_lora", model.q_lora_rank)], DType::Fp8E4m3),
            head_weights: of("indexer.weights_proj", vec![index_heads, hidden.clone()], DType::Bf16),
            blocks: match layer.cmp(&model.candidate_source_layer_id) {
                std::cmp::Ordering::Less => IndexBlocks::Never,
                std::cmp::Ordering::Equal => IndexBlocks::Publishes,
                std::cmp::Ordering::Greater => IndexBlocks::Reads,
            },
        });
        let projection = InputProjection::Fused(of("wqkv_a", vec![Dim::param("q_lora", model.q_lora_rank) + head_dim, hidden], DType::Fp8E4m3));
        Self::new(deployment, &name, compress_ratio, projection, source, index)
    }

    pub fn draft(deployment: &Deployment, stage: u32) -> Self {
        let name = format!("draft.layers.{stage}.attention");
        let of = |local: &str, rows: Dim| weight(&format!("{name}.{local}"), vec![rows, deployment.hidden()], DType::Fp8E4m3);
        let projection = InputProjection::Split { query: of("wq_a", Dim::param("q_lora", deployment.model.q_lora_rank)), key_value: of("wkv", deployment.head_dim()) };
        Self::new(deployment, &name, 0, projection, None, None)
    }
}

pub struct Moe {
    pub norm: Tensor,
    mixes: MhcMixWeights,
    router: Tensor,
    experts: ExpertWeights,
    shared_gate_up: Tensor,
    shared_down: Tensor,
    num_experts: Dim,
    top_k: u32,
    demand: ExpertDemand,
}

impl Moe {
    /// `demand` is the routing of `num_experts` experts, `top_k` per token.
    pub fn new(deployment: &Deployment, name: &str, num_experts: u32, top_k: u32, demand: &ExpertDemand) -> Self {
        let hidden = deployment.hidden();
        let num_experts = Dim::param("num_experts", num_experts);
        let intermediate = Dim::param("moe_intermediate", deployment.model.moe_intermediate_size);
        let shared = intermediate.clone() * deployment.model.num_shared_experts / GPUS;
        let of = |local: &str, shape: Vec<Dim>, dtype: DType| weight(&format!("{name}.{local}"), shape, dtype);
        Moe {
            norm: deployment.norm_weight(&format!("{name}.input_norm")),
            mixes: deployment.mix_weights(&format!("{name}.mhc")),
            router: of("gate", vec![num_experts.clone(), hidden.clone()], DType::Bf16),
            experts: ExpertWeights {
                gate_up: of("experts.gate_up", vec![num_experts.clone() / GPUS, 2 * intermediate.clone(), hidden.clone()], DType::Mxfp4E2m1),
                down: of("experts.down", vec![num_experts.clone() / GPUS, hidden.clone(), intermediate], DType::Mxfp4E2m1),
                score_bias: None,
            },
            shared_gate_up: of("shared.gate_up", vec![2 * shared.clone(), hidden.clone()], DType::Fp8E4m3),
            shared_down: of("shared.down", vec![hidden, shared], DType::Fp8E4m3),
            num_experts,
            top_k,
            demand: demand.clone(),
        }
    }
}

// ───────────────────────── Residual streams ─────────────────────────

/// What a sub-layer starts from: the residual streams [rows, hc, hidden] and its normed input [rows, hidden].
#[derive(Clone, Copy, Stash)]
pub struct SublayerEntry {
    pub streams: Tensor,
    pub input: Tensor,
}

/// How a sub-layer's output returns to the streams.
#[derive(Clone, Copy)]
pub enum Seam {
    /// One launch writes it back and makes the next sub-layer's input with this norm (`_post_fusion`, `models/deepseek_v4_mhc.py:763`).
    IntoNext(Tensor),
    /// Written back alone: the next reader needs the streams first, or it is a draft stage (`boundary_mhc_fusions=False`,
    /// `models/deepseek_v4_dspark.py:595`).
    Alone,
}

/// The streams after a sub-layer.
#[derive(Clone, Copy)]
pub struct SublayerExit {
    pub streams: Tensor,
    /// The combination the next sub-layer's input is made with.
    pub pre: Tensor,
    /// That input, when the seam made it.
    pub input: Option<Tensor>,
}

impl Deployment {
    /// Combines the streams into the next sub-layer's input, unless the seam did.
    pub fn enter(&self, pass: Pass, name: &str, exit: SublayerExit, norm: Tensor) -> SublayerEntry {
        let input = exit.input.unwrap_or_else(|| op::mhc_combine_rms_norm(&pass.name(&format!("{name}.combine_norm")), exit.streams, exit.pre, norm, self.max_rows(pass)));
        SublayerEntry { streams: exit.streams, input }
    }

    /// The mixes of a sub-layer are computed from the streams it started from: beside it in a decode graph, after it otherwise.
    fn sublayer(&self, pass: Pass, name: &str, weights: &MhcMixWeights, entry: SublayerEntry, seam: Seam, body: impl FnOnce(Tensor) -> Tensor) -> SublayerExit {
        let max_rows = self.max_rows(pass);
        let mix = || op::mhc_mix_stats_sinkhorn(&pass.name(&format!("{name}.mixes")), entry.streams, weights, self.sinkhorn_iterations, max_rows);
        let (output, mixes): (Tensor, MhcCarriedMixes) = if pass.is_decode() {
            let (done, mixes) = dsl::start_async(MIXES_STREAM, mix);
            let output = body(entry.input);
            dsl::wait(done);
            (output, mixes)
        } else {
            let output = body(entry.input);
            (output, mix())
        };
        let pre = mixes.pre;
        match seam {
            Seam::IntoNext(norm) => {
                let (streams, input) = op::mhc_post_combine_rms_norm(&pass.name(&format!("{name}.post_combine_norm")), output, entry.streams, mixes, norm, max_rows);
                SublayerExit { streams, pre, input: Some(input) }
            }
            Seam::Alone => {
                let streams = op::mhc_post(&pass.name(&format!("{name}.post")), output, entry.streams, mixes.post, StreamUpdate::NewTensor);
                SublayerExit { streams, pre, input: None }
            }
        }
    }
}

// ───────────────────────── Attention ─────────────────────────

/// Where the layer has side streams, `side` runs on one beside `main` in a graph of at most [`MULTI_STREAM_MAX_ROWS`] rows, and before it
/// otherwise. `side` gets the suffix of its calls' names.
fn beside_window_kv(has_streams: bool, side: impl Fn(&str), main: impl FnOnce() -> Tensor) -> Tensor {
    if !has_streams {
        side("");
        return main();
    }
    let concurrent = BatchPredicate::row_count_at_most(ROWS, MULTI_STREAM_MAX_ROWS);
    let (done, ()) = dsl::when(&concurrent, || dsl::start_async(WINDOW_KV_STREAM, || side("")));
    dsl::when(&concurrent.negated(), || side(SERIAL));
    let output = main();
    dsl::wait(done);
    output
}

impl Deployment {
    /// `selected` holds the keys the last index layer chose, which the compressed layers after it read.
    pub fn attention(&self, pass: Pass, weights: &Attention, entry: SublayerEntry, seam: Seam, selected: &mut Selection) -> SublayerExit {
        self.sublayer(pass, "attn", &weights.mixes, entry, seam, |input| {
            let (query, normed_query) = self.query_and_window_kv(pass, weights, input);
            // The cut layer's KV was written from every row of the chunk before the tail started.
            if let Some(source) = weights.source.as_ref().filter(|_| pass != Pass::Tail) {
                self.write_source_kv(pass, weights.compress_ratio, source, input);
            }
            if let Some(index) = &weights.index {
                self.select_keys(pass, weights.compress_ratio, index, input, normed_query, selected);
            }
            self.attend(pass, weights, query, selected)
        })
    }

    /// Projects the query and the window KV, and writes the latter. Returns the rotated query heads and the normed query rank.
    fn query_and_window_kv(&self, pass: Pass, weights: &Attention, input: Tensor) -> (Tensor, Tensor) {
        let max_rows = self.max_rows(pass);
        let write = |key_value: Tensor, suffix: &str| {
            let rows = live(pass, key_value, "attn.window_kv.live");
            op::latent_norm_rope_cache_write(&pass.name(&format!("attn.window_kv_store{suffix}")), rows, weights.window_norm, self.model.rope_dim, DType::Fp8E4m3, PAGE_TOKENS);
        };
        let rotated = |normed: Tensor| {
            let query = op::gemm_with_quantized_weight(&pass.name("attn.wq_b"), normed, weights.query);
            let heads = RopeHeads { head_dim: self.head_dim(), rope_dim: self.model.rope_dim, max_rows };
            let name = pass.name("attn.q_rope");
            if pass == Pass::Draft {
                return op::rope_rotate_into(&name, query, &heads, self.stored_heads(pass), RopeDirection::Forward);
            }
            op::rope_rotate_in_place(&name, query, &heads, self.stored_heads(pass), RopeDirection::Forward);
            query
        };
        let normalized = |query: Tensor| op::rms_norm(&pass.name("attn.q_norm"), query, weights.query_norm, self.norm_eps);
        match weights.projection {
            InputProjection::Fused(projection) => {
                let projected = op::gemm_with_quantized_weight(&pass.name("attn.wqkv_a"), input, projection);
                dsl::define_parts(projected, &[("query", weights.query_norm.last_dim()), ("key_value", self.head_dim())]);
                let normed = normalized(dsl::part(projected, "query"));
                // A layer that reads compressed keys stays on one stream: its side streams need a FlashInfer CuTe DSL FP8 GEMM, which SM120
                // does not select (`models/deepseek_v4.py:2722`).
                let concurrent = pass == Pass::Verify && weights.compress_ratio == 0;
                let query = beside_window_kv(concurrent, |suffix| write(dsl::part(projected, "key_value"), suffix), || rotated(normed));
                (query, normed)
            }
            InputProjection::Split { query, key_value } => {
                let mut normed = None;
                let project = |suffix: &str| op::gemm_with_quantized_weight(&pass.name(&format!("attn.wkv{suffix}")), input, key_value);
                let rotated = beside_window_kv(true, |suffix| write(project(suffix), suffix), || {
                    let query = normalized(op::gemm_with_quantized_weight(&pass.name("attn.wq_a"), input, query));
                    normed = Some(query);
                    rotated(query)
                });
                (rotated, normed.expect("the main stream projected the query"))
            }
        }
    }

    /// Compresses the rows into the latent cache and stores the index keys made from the same latents
    /// (`_low_ratio_compress_fused`, `layers/attention/deepseek_v4_backend.py:3805`).
    fn write_source_kv(&self, pass: Pass, compress_ratio: u32, source: &SourceWeights, input: Tensor) {
        let input = live(pass, input, "attn.source.live");
        let (project, store) = if compress_ratio == 2 { ("attn.source.wkv_and_score", "attn.source.store_pairs") } else { ("attn.source.wkv", "attn.source.store") };
        let projected = if compress_ratio == 2 {
            op::gemm_fp32_output(&pass.name(project), input, source.projection)
        } else {
            op::gemm(&pass.name(project), input, source.projection.transposed(), GemmOutput::New)
        };
        let head_dim = self.head_dim();
        op::kv_compress_store(&pass.name(store), projected, CompressedEntry::Latent, compress_ratio, head_dim.clone(), Dim::lit(self.model.rope_dim), PAGE_TOKENS);
        let latent = dsl::omitted_writer(&pass.name("attn.source.latent"), &[projected, source.norm], vec![input.shape()[0].clone(), Extent::Fixed(head_dim)], DType::Bf16,
            "no launch of its own: the store before it also returns the latents it wrote, before their rotation");
        let key = op::gemm(&pass.name("attn.source.index_key"), latent, source.index_key.transposed(), GemmOutput::New);
        dsl::omitted_writer(&pass.name("attn.source.index_key_norm"), &[key, source.index_key_norm], vec![], DType::Bf16,
            "no launch of its own: the store after it normalizes and rotates the keys");
        op::dsa_index_cache_append(&pass.name("attn.source.index_key_store"), key, PagedIndexCache {
            block_size: PAGE_TOKENS / compress_ratio,
            quant_block_size: MX_GROUP,
            cache_dtype: DType::Mxfp4E2m1,
            append_scale_format: "ue8m0",
            cache_format: "page_planar_fp4_ue8m0_scale",
        });
    }

    /// Writes the cut layer's KV from every row of the chunk, before the rows are cut (`write_tail_source_kv`,
    /// `layers/attention/deepseek_v4_backend.py:2163`).
    pub fn write_cut_source_kv(&self, weights: &Attention, input: Tensor) {
        let source = weights.source.as_ref().expect("the layer the tail starts at is a KV source");
        self.write_source_kv(Pass::Prefill, weights.compress_ratio, source, input);
    }

    fn select_keys(&self, pass: Pass, compress_ratio: u32, index: &IndexWeights, input: Tensor, normed_query: Tensor, selected: &mut Selection) {
        let query = op::gemm_with_quantized_weight(&pass.name("attn.index.wq_b"), live(pass, normed_query, "attn.index.live_query"), index.query);
        // The selection rotates the query and rounds it to FP4 itself.
        let query = op::quantized_by_consumer(&pass.name("attn.index.query_fp4"), query, DType::Mxfp4E2m1);
        let head_weights = op::gemm(&pass.name("attn.index.head_weights"), live(pass, input, "attn.index.live_input"), index.head_weights.transposed(), GemmOutput::New);
        let model = &self.model;
        let select = |call: &str, max_context_len: u32, blocks: CandidateBlockUse| -> SelectedKeys {
            let indexer = DenseTokenIndexer {
                head_dim: Dim::param("index_dim", model.index_head_dim),
                compress_ratio,
                top_k: model.index_topk,
                candidate_blocks: model.candidate_topk_blocks,
                block_size: model.candidate_block_size,
                max_context_len,
            };
            let name = pass.name(call);
            if pass == Pass::Verify {
                let requests = DecodeIndexRequests {
                    rows_per_request: self.engine.verify_rows(),
                    max_requests: self.engine.max_running_requests,
                    context_capacity: self.engine.context_capacity(),
                };
                return op::dense_indexer_select_decode(&name, query, head_weights, &indexer, requests, blocks);
            }
            // Each request's rows are one launch, and in the tail those are at most a window.
            let max_query_rows = if pass == Pass::Tail { model.sliding_window } else { self.engine.chunked_prefill_size };
            let slots = if compress_ratio == 2 { "attn.index.key_slots_ratio2" } else { "attn.index.key_slots_ratio1" };
            if index.blocks != IndexBlocks::Reads && !selected.gathered_slots.contains(&compress_ratio) {
                dsl::omitted_launch(&pass.name(slots), &[query],
                    "once per chunk and ratio, finds the cache slots of the chunk's keys (scoring.py:203); 34 us at 2,048 tokens of context and 213 us at 1,048,576 on a B200");
            }
            op::dense_indexer_select_prefill(&name, query, head_weights, &indexer, max_query_rows, blocks)
        };
        let filtered = |published: Option<Tensor>| match index.blocks {
            IndexBlocks::Never => ("attn.index.select_all", CandidateBlockUse::AllKeys),
            IndexBlocks::Publishes => ("attn.index.select_and_publish", CandidateBlockUse::Publish),
            IndexBlocks::Reads => ("attn.index.select_within", CandidateBlockUse::Within(published.expect("the publishing layer runs first"))),
        };
        let max_model_len = self.engine.max_model_len;
        let (call, blocks) = filtered(selected.blocks);
        let keys = if pass != Pass::Verify || index.blocks == IndexBlocks::Never {
            select(call, max_model_len, blocks)
        } else {
            // The graph variant without candidate blocks (`layers/attention/deepseek_v4_backend.py:4034`).
            let short = BatchPredicate::flag(FITS_CANDIDATES);
            let all = dsl::when(&short, || select("attn.index.select_all_short", candidate_tokens(model).min(max_model_len), CandidateBlockUse::AllKeys));
            let long = dsl::when(&short.negated(), || select(call, max_model_len, blocks));
            SelectedKeys { indices: dsl::select(&short, all.indices, long.indices, &pass.name("attn.index.selected")), blocks: long.blocks }
        };
        selected.gathered_slots.push(compress_ratio);
        selected.indices = Some(keys.indices);
        selected.blocks = keys.blocks.or(selected.blocks);
    }

    fn attend(&self, pass: Pass, weights: &Attention, query: Tensor, selected: &Selection) -> Tensor {
        let (model, engine) = (&self.model, &self.engine);
        let window = model.sliding_window;
        let (query_rows, visibility, window_index_capacity) = match pass {
            Pass::Draft => (
                PagedQueryRows::PerRequest { rows: engine.draft_tokens, max_requests: engine.max_running_requests },
                SwaVisibility::Block,
                (window + engine.draft_tokens).next_multiple_of(WINDOW_INDEX_STEP),
            ),
            Pass::Verify => (PagedQueryRows::PerRequest { rows: engine.verify_rows(), max_requests: engine.max_running_requests }, SwaVisibility::Causal, window),
            Pass::Prefill | Pass::Tail => (PagedQueryRows::OneRequest { max_rows: engine.chunked_prefill_size }, SwaVisibility::Causal, window),
        };
        let attention = PagedLatentAttention {
            query_rows,
            max_model_len: engine.max_model_len,
            num_heads: self.local_heads(),
            head_dim: self.head_dim(),
            value_dim: self.head_dim(),
            window,
            window_index_capacity,
            visibility,
            window_pool_tokens: engine.window_pool_tokens(window),
            page_size: PAGE_TOKENS,
            cache_dtype: DType::Fp8E4m3,
        };
        let compressed = (weights.compress_ratio > 0).then(|| CompressedKeys {
            indices: selected.indices.expect("an index layer runs before every compressed layer"),
            compress_ratio: weights.compress_ratio,
        });
        let call = match weights.compress_ratio {
            0 => "attn.window",
            1 => "attn.window_and_keys_ratio1",
            _ => "attn.window_and_keys_ratio2",
        };
        let values = op::paged_sparse_mla(&pass.name(call), live(pass, query, "attn.live_query"), compressed, &attention);
        let values = padded(pass, values, "attn.values");
        let heads = RopeHeads { head_dim: self.head_dim(), rope_dim: model.rope_dim, max_rows: self.max_rows(pass) };
        op::rope_rotate_in_place(&pass.name("attn.inverse_rope"), values, &heads, self.stored_heads(pass), RopeDirection::Inverse);
        let grouped = op::dsa::batched_gemm(&pass.name("attn.wo_a"), values, weights.output_groups);
        let output = op::gemm_with_quantized_weight(&pass.name("attn.wo_b"), grouped, weights.output);
        op::all_reduce(&pass.name("attn.all_reduce"), output, self.group())
    }
}

/// The keys the last index layer selected.
#[derive(Clone, Debug, Default)]
pub struct Selection {
    indices: Option<Tensor>,
    /// Candidate blocks of the publishing layer.
    blocks: Option<Tensor>,
    /// Compression ratios whose key slots this chunk has already looked up.
    gathered_slots: Vec<u32>,
}

// ───────────────────────── MoE ─────────────────────────

impl Deployment {
    pub fn moe(&self, pass: Pass, weights: &Moe, entry: SublayerEntry, seam: Seam) -> SublayerExit {
        self.sublayer(pass, "ffn", &weights.mixes, entry, seam, |input| {
            let shared = || {
                let gate_up = op::gemm_with_quantized_weight(&pass.name("ffn.shared.gate_up"), input, weights.shared_gate_up);
                let activated = op::clamped_swiglu(&pass.name("ffn.shared.act"), gate_up, weights.shared_down.last_dim(), self.constants.swiglu_limit);
                op::gemm_with_quantized_weight(&pass.name("ffn.shared.down"), activated, weights.shared_down)
            };
            let (routed, shared) = if pass.is_decode() {
                // `forward_normal_dual_stream`, `models/deepseek_v2.py:1173`.
                let (done, shared) = dsl::start_async(SHARED_EXPERT_STREAM, shared);
                let routed = self.routed_experts(pass, weights, input);
                dsl::wait(done);
                (routed, shared)
            } else {
                let shared = shared();
                (self.routed_experts(pass, weights, input), shared)
            };
            op::all_reduce(&pass.name("ffn.all_reduce"), op::add(&pass.name("ffn.add_shared"), routed, shared), self.group())
        })
    }

    fn routed_experts(&self, pass: Pass, weights: &Moe, input: Tensor) -> Tensor {
        let logits = op::gemm_fp32_output(&pass.name("ffn.router"), input, weights.router);
        let (expert_weights, expert_ids) = op::sqrt_softplus_topk(&pass.name("ffn.top_k"), logits, weights.top_k, None);
        let routing = ExpertRouting {
            num_experts: weights.num_experts.clone(),
            top_k: weights.top_k,
            n_group: 1,
            topk_group: 1,
            scaling_numerator: 1,
            scaling_denominator: 1,
            method: "precomputed_dsv4".into(),
            demand: weights.demand.clone(),
            gated_activation: None,
            extra_token_points: Vec::new(),
            rule: self.constants.routing.clone(),
            swiglu_limit: self.constants.swiglu_limit,
        };
        // The experts' launch quantizes the activations itself.
        let quantized = op::quantized_by_consumer(&pass.name("ffn.experts.input_mxfp8"), input, DType::Mxfp8E4m3);
        op::gathered_fused_moe(&pass.name("ffn.experts"), quantized, DType::Bf16, MX_GROUP, &[expert_weights, expert_ids], weights.experts, &routing, ROUTED_ROWS, 0, None)
    }
}
