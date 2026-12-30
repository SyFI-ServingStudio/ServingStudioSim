//! The residual stream boundary (mHC) and the attention sublayer: sliding-window KV, compressed KV and the token indexer.
//!
//! Both engines run projections → KV writes → indexer top-k → sparse attention → grouped output projection on the same tensors. vLLM
//! puts more small pieces on side streams; DeepInfer only the input projections, and it has separate kernels for prefill and decode.

use crate::config::{DeepseekV41AttentionEntry, DeepseekV41IndexRole, DeepseekV41ModelCfg, LayerKind};
use crate::rules::batch::{
    loaded_keys, stored_keys, AUX_STREAM, DECODE_LAUNCH_ROWS, DECODE_SEGMENT_ROWS, HAS_DECODE, MHC_OVERLAP, PREFILL_ROWS, SEGMENT_ROWS,
    SPLITS_AT_CUT, WINDOW_KEYS,
};
use crate::rules::vllm::MULTI_STREAM_GEMM_TOKEN_THRESHOLD;
use op::compound::paged_token_indexer::CandidateRole;
use kernel::bridge::DType;
use kernel::kernels::compressed_sparse_mla_rope_cast::SWAPAB_MAX_TOKENS;
use kernel::kernels::mega_mhc::SF_LAYOUT_GEMM;
use kernel::Dim;
use language::batch::{BatchPredicate, RowCountSource};
use language::config_constants::ConfigConstants;
use language::dsl::{self, Approximation, AsyncStream, Extent, Stash, Tensor};
use op::{
    self, AllReducePath, CandidateBlocks, ChunkedIndexerSchedule, CommunicationGroup, CompressedTokenIndexer, GemmOutput, NormRopeCast, PrefillChunkPlanner,
    WindowedSparseMla, MhcBoundary, MhcMix, StreamUpdate,
};


pub const ROWS: RowCountSource = RowCountSource::PaddedTokens;
pub const MHC_STREAM: AsyncStream = AsyncStream::new("mhc");
const COMPRESSOR_STREAM: AsyncStream = AsyncStream::new("compressor");
const INDEXER_STREAM: AsyncStream = AsyncStream::new("indexer");

/// Bytes per quantized cache record: compressed KV is NVFP4, an index key is FP8 plus one fp32 scale (not for the MXFP8 window).
const COMPRESSED_RECORD_BYTES: u32 = 288;
const INDEX_KEY_SCALE_BYTES: u32 = 4;

/// Name suffix of the serial copy of a piece that can run on a side stream.
pub const SERIAL: &str = ".serial";

/// vLLM's physical layout (kernel padding, page sizes).
#[derive(Clone, Copy, Debug)]
pub struct VllmLayout {
    pub padded_heads: u32,
    pub swa_page_rows: u32,
    pub kv_block_size: u32,
    /// Keys per index page at ratio 1 (the most the kernel supports).
    pub ratio1_index_page_keys: u32,
    pub prefill_chunk_size: u32,
    /// Whether the build has DeepSelect. With it the candidate source layer selects blocks on DeepSelect, and the layers after it score only
    /// the keys of those blocks instead of masking dense logits. That sparse scoring is not modeled: their logits and top-k are
    /// priced dense and nothing is masked. In the 2026-11 TP4 capture the two cost the same per layer (26.8 us at decode), and what the
    /// layers share once per step (expanding the candidates and their schedule, about 25 us) has no price.
    pub deep_select: bool,
    /// Counterfactual switch: run all side-stream work serially.
    pub serialize_streams: bool,
}

/// DeepInfer's cache layout and per-step schedule.
#[derive(Clone, Copy, Debug)]
pub struct DeepInferLayout {
    pub kv_page_tokens: u32,
    /// A request's sliding-window ring: the window plus the rows kept for rollback.
    pub swa_ring_rows: u32,
    pub decode_rows_per_request: u32,
}

#[derive(Clone, Copy, Debug)]
pub enum EngineLayout {
    Vllm(VllmLayout),
    DeepInfer(DeepInferLayout),
}

/// Widths and deployment limits shared by all layers.
#[derive(Clone, Debug)]
pub struct Geometry {
    pub model: DeepseekV41ModelCfg,
    pub hidden: Dim,
    pub hc: Dim,
    /// How many ranks the attention and dense projections are split over.
    pub tensor_parallel: CommunicationGroup,
    /// The most rows one rank runs in a step.
    pub max_rank_rows: u32,
    pub max_model_len: u32,
    pub max_num_batched_tokens: u32,
    pub engine: EngineLayout,
    /// Math constants that only appear in the recording.
    pub constants: ConfigConstants,
}

impl Geometry {
    pub fn vllm(&self) -> Option<&VllmLayout> {
        match &self.engine {
            EngineLayout::Vllm(layout) => Some(layout),
            EngineLayout::DeepInfer(_) => None,
        }
    }

    /// rows as a GEMM's MXFP8 input: vLLM's linear quantizes them itself, DeepInfer's takes what the kernel before wrote.
    pub fn gemm_input(&self, name: &str, rows: Tensor) -> Tensor {
        let quantized = if self.vllm().is_some() { op::quantized_by_consumer } else { op::quantized_by_producer };
        quantized(name, rows, DType::Mxfp8E4m3)
    }

    pub fn row(&self, width: impl Into<Dim>) -> Vec<Extent> {
        vec![Extent::BatchRows(ROWS), Extent::Fixed(width.into())]
    }

    /// Side streams are available.
    pub fn has_streams(&self) -> bool {
        self.vllm().is_some_and(|layout| !layout.serialize_streams)
    }

    pub fn all_reduce(&self, name: &str, value: Tensor) -> Tensor {
        if self.tensor_parallel.rank_count == 1 {
            return value;
        }
        op::tensor_parallel_all_reduce(name, value, AllReducePath::FusionThenCommunicator { max_rows: self.max_rank_rows }, self.tensor_parallel)
    }
}

/// Runs sides on their streams. When gate holds they run beside main, otherwise serially after it; with streams off always serially.
/// Returns main's output and each side's output.
pub fn beside<Main>(streams_on: bool, gate: &BatchPredicate, sides: &[(AsyncStream, &dyn Fn(&str) -> Tensor)], main: impl FnOnce() -> Main) -> (Main, Vec<Tensor>) {
    if !streams_on {
        let output = main();
        return (output, sides.iter().map(|(_, side)| side("")).collect());
    }
    let issued: Vec<_> = dsl::when(gate, || sides.iter().map(|(stream, side)| dsl::start_async(*stream, || side(""))).collect());
    let output = main();
    issued.iter().for_each(|(handle, _)| dsl::wait(*handle));
    let serial: Vec<Tensor> = dsl::when(&gate.negated(), || sides.iter().map(|(_, side)| side(SERIAL)).collect());
    let joined = issued.iter().zip(serial).map(|((_, concurrent), serial)| dsl::select(gate, *concurrent, serial, "beside.joined")).collect();
    (output, joined)
}

// ───────────────────────── Residual stream ─────────────────────────

/// The residual stream: hc bf16 streams [rows, hc, hidden], and the fp32 coefficients of the next mix [rows, hc·(2 + hc)] (hc each for pre
/// and post, hc×hc for res). pending is the previous sublayer's output, not yet written back: that is fused with the next sublayer's pre.
#[derive(Clone, Copy, Stash)]
pub struct ResidualStream {
    pub streams: Tensor,
    pub mixes: Tensor,
    pub pending: Tensor,
    /// The index the latest index source layer selected; later compressed layers that do not select their own read it.
    pub selected_index: Option<Tensor>,
}

/// A sublayer's input: bf16, and the MXFP8 that DeepInfer's boundary kernel writes with it.
#[derive(Clone, Copy)]
pub struct SublayerInput {
    pub bf16: Tensor,
    pub mxfp8: Tensor,
}

impl SublayerInput {
    /// vLLM: the quantization is fused into the downstream GEMM.
    pub fn quantized_downstream(name: &str, bf16: Tensor) -> Self {
        SublayerInput { bf16, mxfp8: op::quantized_by_consumer(&format!("{name}.mxfp8"), bf16, DType::Mxfp8E4m3) }
    }
}

impl Geometry {
    pub fn stream_row(&self) -> Vec<Dim> {
        vec![self.hc.clone(), self.hidden.clone()]
    }

    /// The mHC weights of one sublayer boundary. The dtype of the projection in the checkpoint has not been checked.
    pub fn mhc_boundary(&self, layer_prefix: &str, sublayer: &str, norm_name: &str) -> MhcBoundary {
        MhcBoundary::declare(layer_prefix, sublayer, norm_name, &self.hc, &self.hidden, None, &self.constants, StreamUpdate::InPlace)
    }

    fn mix_width(&self) -> Dim {
        Dim::lit(self.model.hc_mult * (2 + self.model.hc_mult))
    }

    /// Expands the embedding output to hc streams.
    pub fn open_stream(&self, embedded: Tensor) -> ResidualStream {
        let streams = op::row_stream("attn.entry.hc_expand", ROWS, &[embedded], &[("streams", self.stream_row(), embedded.dtype())])[0];
        let mixes = match self.engine {
            // The first layer's own pre writes it ([`Self::standalone_pre`]).
            EngineLayout::Vllm(_) => self.unwritten_mixes(),
            EngineLayout::DeepInfer(_) => self.omitted_mixes("attn.entry.first_mixes", &[embedded],
                "fills the pre coefficients the first layer mixes with: one for path 0, zero for the others"),
        };
        ResidualStream { streams, mixes, pending: embedded, selected_index: None }
    }

    /// Mix coefficients that the boundary kernel writes in place; the fused kernel does not list them as a separate output.
    pub fn unwritten_mixes(&self) -> Tensor {
        let mixes = dsl::uninitialized_activation("mhc.mixes", self.row(self.mix_width()), DType::Fp32, false);
        self.define_mix_parts(mixes);
        mixes
    }

    /// Coefficients written by a launch that is not recorded.
    pub fn omitted_mixes(&self, name: &str, reads: &[Tensor], what: &'static str) -> Tensor {
        let mixes = dsl::omitted_writer(name, reads, self.row(self.mix_width()), DType::Fp32, what);
        self.define_mix_parts(mixes);
        mixes
    }

    pub fn define_mix_parts(&self, mixes: Tensor) {
        let hc = self.model.hc_mult;
        dsl::define_parts(mixes, &[("pre", Dim::lit(hc)), ("post", Dim::lit(hc)), ("res", Dim::lit(hc * hc))]);
    }

    /// Unfused post: writes pending back to the streams and returns them.
    pub fn standalone_post(&self, name: &str, rows: RowCountSource, stream: &ResidualStream) -> Tensor {
        let mix_part = |part: &str| dsl::view_with_rows(dsl::part(stream.mixes, part), rows, &format!("{name}.{part}"));
        let mix = MhcMix { post: mix_part("post"), comb: mix_part("res") };
        let streams = dsl::view_with_rows(stream.streams, rows, &format!("{name}.streams"));
        let stream_update = match self.engine {
            EngineLayout::Vllm(_) => StreamUpdate::NewTensor,
            EngineLayout::DeepInfer(_) => StreamUpdate::InPlace,
        };
        op::mhc_post(name, stream.pending, streams, mix, stream_update)
    }

    /// Unfused pre: mixes the sublayer input from the streams, norm included.
    pub fn standalone_pre(&self, prefix: &str, stream: &mut ResidualStream, norm_weight: Option<Tensor>, max_rows: u32) -> SublayerInput {
        match self.engine {
            EngineLayout::Vllm(_) => {
                stream.mixes = op::row_stream(&format!("{prefix}.hc_prenorm"), ROWS, &[stream.streams], &[("mixes", vec![self.mix_width()], DType::Fp32)])[0];
                self.define_mix_parts(stream.mixes);
                let normed = op::row_stream(&format!("{prefix}.pre_big_fuse"), ROWS, &[stream.streams, stream.mixes], &[("output", vec![self.hidden.clone()], DType::Bf16)])[0];
                SublayerInput::quantized_downstream(prefix, normed)
            }
            EngineLayout::DeepInfer(_) => {
                let mixed = op::mhc_shifted_pre(&format!("{prefix}.mhc_shifted_pre"), stream.streams, stream.mixes);
                let weight = norm_weight.expect("DeepInfer runs the norm separately after pre");
                let (mxfp8, bf16) = op::rms_norm_cast(&format!("{prefix}.attn_norm"), mixed, weight, true, max_rows);
                SublayerInput { bf16: bf16.expect("bf16 was requested"), mxfp8 }
            }
        }
    }

    /// The boundary between two sublayers: normally one fused post + pre. In a small FULL graph vLLM splits it: post and the input mix
    /// run on the main stream, and the next coefficients ([`next_mixes`](Self::next_mixes)) beside the whole sublayer.
    pub fn enter(&self, prefix: &str, stream: &mut ResidualStream, boundary: &MhcBoundary, scale_layout: &str) -> SublayerInput {
        if self.vllm().is_none() {
            let (bf16, mxfp8) = op::mega_mhc(&format!("{prefix}.entry.mega_mhc"), stream.pending, stream.streams, stream.mixes, scale_layout);
            return SublayerInput { bf16, mxfp8 };
        }
        let overlap = BatchPredicate::flag(MHC_OVERLAP);
        // The boundary kernel updates stream.mixes in place ([`Self::unwritten_mixes`]), so the op's returned coefficients are unused.
        let mix = MhcMix { post: dsl::part(stream.mixes, "post"), comb: dsl::part(stream.mixes, "res") };
        let fused = || op::mhc_fused_post_pre_rms_norm(&format!("{prefix}.entry.mhc_fused"), stream.pending, stream.streams, mix, boundary).1;
        let bf16 = dsl::if_else(&overlap.negated(), &format!("{prefix}.input"), fused, || {
            op::mhc_post(&format!("{prefix}.mhc_overlap.post"), stream.pending, stream.streams, mix, StreamUpdate::InPlace);
            op::row_stream(&format!("{prefix}.mhc_overlap.pre_input"), ROWS, &[stream.streams, stream.mixes], &[("output", vec![self.hidden.clone()], DType::Bf16)])[0]
        });
        SublayerInput::quantized_downstream(prefix, bf16)
    }

    /// The mix coefficients a split boundary computes separately.
    pub fn next_mixes(&self, prefix: &str, stream: &ResidualStream, boundary: &MhcBoundary) {
        dsl::when(&BatchPredicate::flag(MHC_OVERLAP), || op::mhc_pre_rms_norm(&format!("{prefix}.mhc_overlap.coefficients"), stream.streams, boundary));
    }

    /// The boundary and the sublayer after it, with the mix coefficients beside it.
    pub fn boundary<Body>(&self, prefix: &str, stream: &mut ResidualStream, boundary: &MhcBoundary, scale_layout: &str, body: impl FnOnce(SublayerInput) -> Body) -> Body {
        let input = self.enter(prefix, stream, boundary, scale_layout);
        if self.vllm().is_none() {
            return body(input);
        }
        if !self.has_streams() {
            let output = body(input);
            self.next_mixes(prefix, stream, boundary);
            return output;
        }
        let (done, _) = dsl::start_async(MHC_STREAM, || self.next_mixes(prefix, stream, boundary));
        let output = body(input);
        dsl::wait(done);
        output
    }
}

// ───────────────────────── Attention ─────────────────────────

pub struct AttentionBlock {
    geometry: Geometry,
    kind: LayerKind,
    heads: u32,
    output_groups: u32,
    attention: WindowedSparseMla,
    indexer: Option<CompressedTokenIndexer>,
    /// Builds the step's sliding-window index (DeepInfer: the first layer, and the cut layer, whose rows shrink after replay).
    builds_window_index: bool,
    /// The entry boundary; its norm is the RMSNorm weight of the sublayer input.
    mhc: MhcBoundary,
    query_norm: Tensor,
    kv_norm: Tensor,
    /// q_a and kv joined into one weight.
    query_kv_down: Tensor,
    query_up: Tensor,
    kv_score: Option<Tensor>,
    index_weights: Option<Tensor>,
    index_key: Option<Tensor>,
    index_query: Option<Tensor>,
    output_down: Tensor,
    output_up: Tensor,
}

/// What attention still needs after the projections and cache writes.
struct Projected {
    query: Option<Tensor>,
    index_query: Option<Tensor>,
    index_weights: Option<Tensor>,
    window_kv: Tensor,
}

impl AttentionBlock {
    pub fn new(name: &str, geometry: &Geometry, kind: LayerKind, builds_window_index: bool) -> Self {
        let model = &geometry.model;
        let ranks = geometry.tensor_parallel.rank_count;
        let (heads, output_groups) = (model.num_attention_heads / ranks, model.o_groups / ranks);
        let ratio = kind.attention.compress_ratio;
        let head_dim = Dim::param("head_dim", model.head_dim);
        let query_rank = Dim::param("q_lora_rank", model.q_lora_rank);
        let output_rank = Dim::param("o_lora_rank", model.o_lora_rank);
        let index_width = Dim::param("index_heads", model.index_num_heads) * Dim::param("index_head_dim", model.index_head_dim);
        let hidden = geometry.hidden.clone();
        let weight = |local: &str, shape: Vec<Dim>, dtype: DType| dsl::parameter(&format!("{name}.{local}.weight"), shape, dtype);
        let is_index_source = kind.attention.index != DeepseekV41IndexRole::None;
        let is_index_owner = kind.attention.index == DeepseekV41IndexRole::Owner;
        AttentionBlock {
            kind,
            heads,
            output_groups,
            attention: WindowedSparseMla {
                head_dim: head_dim.clone(),
                rope_dim: Dim::param("rope_dim", model.rope_dim),
                window_size: model.sliding_window,
                compress_ratio: ratio,
                index_topk: model.index_topk,
                swa_cache_format: "mxfp8",
                compressed_cache_format: "nvfp4",
                output_dtype: DType::Fp8E4m3,
            },
            indexer: is_index_source.then(|| CompressedTokenIndexer {
                heads: Dim::param("index_heads", model.index_num_heads),
                head_dim: Dim::param("index_head_dim", model.index_head_dim),
                top_k: model.index_topk,
                compress_ratio: ratio,
                candidate: kind.attention.candidate,
                max_model_len: geometry.max_model_len,
            }),
            builds_window_index,
            mhc: geometry.mhc_boundary(name, "attn", "input_norm"),
            query_norm: weight("q_a_norm", vec![query_rank.clone()], DType::Bf16),
            kv_norm: weight("kv_norm", vec![head_dim.clone()], DType::Bf16),
            query_kv_down: weight("fused_wqa_wkv", vec![query_rank.clone() + head_dim.clone(), hidden.clone()], DType::Mxfp8E4m3),
            query_up: weight("wq_b", vec![head_dim.clone() * heads, query_rank.clone()], DType::Mxfp8E4m3),
            kv_score: kind.attention.kv_source.then(|| weight("compressor.kv_score_proj", vec![head_dim.clone() * ratio, hidden.clone()], DType::Bf16)),
            index_weights: is_index_source.then(|| weight("indexer.weights_proj", vec![Dim::param("index_heads", model.index_num_heads), hidden.clone()], DType::Bf16)),
            index_key: is_index_owner.then(|| weight("indexer.wk", vec![Dim::param("index_head_dim", model.index_head_dim), head_dim.clone()], DType::Bf16)),
            index_query: is_index_source.then(|| weight("indexer.wq_b", vec![index_width, query_rank], DType::Mxfp8E4m3)),
            output_down: weight("wo_a", vec![Dim::lit(output_groups), output_rank.clone(), Dim::lit(model.num_attention_heads * model.head_dim / model.o_groups)], DType::Mxfp8E4m3),
            output_up: weight("wo_b", vec![hidden, output_rank * output_groups], DType::Mxfp8E4m3),
            geometry: geometry.clone(),
        }
    }

    /// The sublayer. after_engram: input already mixed by the Engram block (that layer has no entry). Output goes to stream.pending.
    pub fn forward(&self, stream: &mut ResidualStream, after_engram: Option<SublayerInput>, is_cut: bool) {
        let mut selected_index = stream.selected_index;
        stream.pending = self.with_entry(stream, after_engram, |input| self.attend(input, is_cut, &mut selected_index));
        stream.selected_index = selected_index;
    }

    /// The cut layer's KV-only pass over all rows: entry, projections, cache writes, no attention. The residual stream ends here.
    pub fn write_kv(&self, stream: ResidualStream) {
        let mut stream = stream;
        self.with_entry(&mut stream, None, |input| match self.geometry.engine {
            EngineLayout::Vllm(layout) => drop(self.vllm_projections(&layout, input, true)),
            EngineLayout::DeepInfer(layout) => drop(self.deepinfer_projections(&layout, input, true, false)),
        });
    }

    fn with_entry<Body>(&self, stream: &mut ResidualStream, after_engram: Option<SublayerInput>, body: impl FnOnce(SublayerInput) -> Body) -> Body {
        match self.kind.attention.entry {
            DeepseekV41AttentionEntry::Layer0Pre => {
                let input = self.geometry.standalone_pre("attn.entry", stream, Some(self.mhc.norm), self.geometry.max_rank_rows);
                body(input)
            }
            DeepseekV41AttentionEntry::AfterEngram => body(after_engram.expect("the Engram block gives an Engram layer its input")),
            DeepseekV41AttentionEntry::FusedPostPre => self.geometry.boundary("attn", stream, &self.mhc, SF_LAYOUT_GEMM, body),
        }
    }

    /// shared_index is the index an earlier layer selected; a layer that selects its own replaces it.
    fn attend(&self, input: SublayerInput, is_cut: bool, shared_index: &mut Option<Tensor>) -> Tensor {
        let attended = match self.geometry.engine {
            EngineLayout::Vllm(layout) => self.vllm_attention(&layout, input, shared_index),
            EngineLayout::DeepInfer(layout) => self.deepinfer_attention(&layout, input, is_cut, shared_index),
        };
        // The attention epilogue writes MXFP8.
        let live = op::quantized_by_producer("attn.output.mxfp8", self.live_heads(attended), DType::Mxfp8E4m3);
        let grouped = op::dsa::batched_gemm("attn.wo_a", live, self.output_down);
        let output = op::gemm("attn.wo_b", grouped, self.output_up.transposed(), GemmOutput::New);
        self.geometry.all_reduce("attn.tp_all_reduce", output)
    }

    /// The `heads` real heads at the front of a row padded to padded_heads.
    fn live_heads(&self, padded: Tensor) -> Tensor {
        let live_width = self.head_dim() * self.heads;
        if padded.last_dim() == live_width {
            return padded;
        }
        dsl::define_parts(padded, &[("live_heads", live_width.clone()), ("padding", padded.last_dim() - live_width)]);
        dsl::part(padded, "live_heads")
    }

    fn head_dim(&self) -> Dim {
        self.attention.head_dim.clone()
    }

    /// The index a compressed layer reads: its own, or that of the nearest earlier index source layer (one buffer per step).
    fn topk_index(&self, selected: Option<Tensor>, shared_index: &mut Option<Tensor>) -> Option<Tensor> {
        if selected.is_some() {
            *shared_index = selected;
        }
        (self.attention.compress_ratio > 0).then(|| shared_index.expect("a compressed layer needs an index source layer before it"))
    }

    /// Prefill and decode requests each write their own rows.
    fn output_buffer(&self, query: Tensor) -> Tensor {
        dsl::uninitialized_activation("attn.output", query.shape(), self.attention.output_dtype, false)
    }

    /// Table entries of the blocks each row selected, prepared before the model runs. In speculative deployments that launch is recorded
    /// as `plumbing.preprocess.gather_block_tables`.
    fn block_table_entries(&self) -> Tensor {
        dsl::input_port("attn.block_table_entries", self.geometry.row(self.attention.index_topk), DType::Fp32, false)
    }

    /// The projections: fused_wqa_wkv; with few rows, the compressor's kv_score and the indexer's per-head weights run beside it, each on
    /// its own stream. Both engines use this schedule. Returns ([q_a | kv], kv_score, per-head weights).
    fn input_projections(&self, streams_on: bool, input: SublayerInput) -> (Tensor, Option<Tensor>, Option<Tensor>) {
        let model = &self.geometry.model;
        let kv_score = |suffix: &str| op::gemm_fp32_output(&format!("attn.compressor.kv_score_proj{suffix}"), input.bf16, self.kv_score.unwrap());
        let index_weights = |suffix: &str| {
            let output = [("output", vec![Dim::lit(model.index_num_heads)], DType::Bf16)];
            op::row_stream(&format!("attn.indexer.weights_proj{suffix}"), ROWS, &[input.bf16, self.index_weights.unwrap()], &output)[0]
        };
        let mut sides: Vec<(AsyncStream, &dyn Fn(&str) -> Tensor)> = Vec::new();
        if self.kv_score.is_some() {
            sides.push((COMPRESSOR_STREAM, &kv_score));
        }
        if self.index_weights.is_some() {
            sides.push((INDEXER_STREAM, &index_weights));
        }
        let few_rows = BatchPredicate::row_count_at_most(ROWS, MULTI_STREAM_GEMM_TOKEN_THRESHOLD);
        let (packed, side_outputs) = beside(streams_on, &few_rows, &sides, || op::gemm("attn.fused_wqa_wkv", input.mxfp8, self.query_kv_down.transposed(), GemmOutput::New));
        let kv_score = self.kv_score.map(|_| side_outputs[0]);
        let index_weights = self.index_weights.map(|_| *side_outputs.last().unwrap());
        (packed, kv_score, index_weights)
    }

    // ───── vLLM ─────

    fn vllm_projections(&self, layout: &VllmLayout, input: SublayerInput, kv_only: bool) -> Projected {
        let model = &self.geometry.model;
        let streams_on = !layout.serialize_streams;
        let ratio = self.attention.compress_ratio;
        let compressor_row = vec![self.head_dim() * ratio];

        let (packed, kv_score, index_weights) = self.input_projections(streams_on, input);

        // q_a and kv are normalized together; q_a is written directly as the MXFP8 that wq_b reads.
        let query_rank = Dim::param("q_lora_rank", model.q_lora_rank);
        let normed = op::row_stream("attn.qk_rmsnorm", ROWS, &[packed, self.query_norm, self.kv_norm], &[("normed", vec![packed.last_dim()], DType::Bf16)])[0];
        dsl::define_parts(normed, &[("q_a", query_rank), ("kv", self.head_dim())]);
        let latent_query = op::quantized_by_producer("attn.q_a.mxfp8", dsl::part(normed, "q_a"), DType::Mxfp8E4m3);
        let kv = dsl::part(normed, "kv");

        // Cache writes: the compressor saves state and inserts rows on the aux stream, beside q_b, window insert and indexer prep.
        let aux = BatchPredicate::flag(AUX_STREAM);
        let save_state = |suffix: &str| {
            op::row_stream(&format!("attn.compressor.norm{suffix}"), ROWS, &[kv_score.unwrap()], &[("state", compressor_row.clone(), DType::Fp32)])[0]
        };
        let sides: &[(AsyncStream, &dyn Fn(&str) -> Tensor)] = &[(COMPRESSOR_STREAM, &save_state)];
        let (query, state) = beside(streams_on, &aux, if kv_score.is_some() { sides } else { &[] }, || {
            let query = (!kv_only).then(|| op::gemm("attn.wq_b", latent_query, self.query_up.transposed(), GemmOutput::New));
            op::q_pad_kv_rope_mxfp8_insert("attn.kv_insert", query, kv, self.heads, layout.padded_heads, layout.swa_page_rows)
        });
        let insert_compressed = |suffix: &str| {
            let compressed = op::approximate_view("attn.compressor.compressed", state[0], self.geometry.row(self.head_dim()), DType::Bf16,
                Approximation::Undefined("the insert reads one pooled bf16 K/V row per compressed entry; what pools the saved state is not recorded"));
            let record = [("record", vec![Dim::lit(COMPRESSED_RECORD_BYTES / ratio)], DType::Fp8E4m3)];
            op::row_stream(&format!("attn.compressor.insert{suffix}"), ROWS, &[compressed], &record)[0]
        };
        let sides: &[(AsyncStream, &dyn Fn(&str) -> Tensor)] = &[(COMPRESSOR_STREAM, &insert_compressed)];
        let (index_query, _) = beside(streams_on, &aux, if kv_score.is_some() { sides } else { &[] }, || {
            if let Some(weight) = self.index_key {
                let key = op::row_stream("attn.indexer.wk", ROWS, &[kv, weight], &[("key", vec![Dim::lit(model.index_head_dim)], DType::Bf16)])[0];
                let record = [("record", vec![Dim::lit((model.index_head_dim + INDEX_KEY_SCALE_BYTES) / ratio)], DType::Fp8E4m3)];
                op::row_stream("attn.indexer.k_store", ROWS, &[key], &record);
            }
            let weight = self.index_query.filter(|_| !kv_only)?;
            let query = op::gemm("attn.indexer.wq_b", latent_query, weight.transposed(), GemmOutput::New);
            let outputs = [("query", vec![query.last_dim()], DType::Fp8E4m3), ("weights", vec![Dim::lit(model.index_num_heads)], DType::Fp32)];
            let prepared = op::row_stream("attn.indexer.q_rope", ROWS, &[query, index_weights.unwrap()], &outputs);
            Some((prepared[0], prepared[1]))
        });
        Projected { query, index_query: index_query.map(|(query, _)| query), index_weights: index_query.map(|(_, weights)| weights), window_kv: kv }
    }

    fn vllm_attention(&self, layout: &VllmLayout, input: SublayerInput, shared_index: &mut Option<Tensor>) -> Tensor {
        let geometry = &self.geometry;
        let projected = self.vllm_projections(layout, input, false);
        let query = projected.query.expect("attention needs a query");
        let top_k = self.attention.index_topk;
        let selected = self.indexer.as_ref().map(|indexer| {
            let kv_block = if indexer.compress_ratio == 1 { layout.ratio1_index_page_keys } else { layout.kv_block_size };
            let mut indexer = indexer.clone();
            if layout.deep_select && indexer.candidate == CandidateRole::Consumer {
                indexer.candidate = CandidateRole::None;
            }
            let blocks = CandidateBlocks { topk_blocks: geometry.model.candidate_topk_blocks, block_size: geometry.model.candidate_block_size };
            op::paged_token_indexer("attn.indexer", projected.index_query.unwrap(), projected.index_weights.unwrap(), &indexer, kv_block / indexer.compress_ratio, blocks)
        });
        let has_decode = BatchPredicate::flag(HAS_DECODE);
        let index = self.topk_index(selected, shared_index);
        if let Some(local_index) = index {
            // Local indices plus their block table entries → global slot numbers, and one length per row.
            let block_entries = self.block_table_entries();
            dsl::when(&has_decode, || {
                op::row_stream("attn.global_topk_remap", DECODE_LAUNCH_ROWS, &[local_index, block_entries], &[("slots", vec![Dim::lit(top_k)], DType::Fp32), ("length", vec![Dim::lit(1)], DType::Fp32)]);
            });
        }
        let planner = PrefillChunkPlanner {
            max_model_len: geometry.max_model_len,
            max_num_batched_tokens: geometry.max_num_batched_tokens,
            prefill_chunk_size: layout.prefill_chunk_size,
        };
        let attended = self.output_buffer(query);
        dsl::when(&BatchPredicate::has_prefill(), || op::compressed_sparse_mla_prefill("attn.prefill", query, index, &self.attention, planner, attended));
        let decode = |name: &str, query: Tensor, output: Tensor| op::compressed_sparse_mla_decode(name, query, index, &self.attention, output);
        // With compressed KV and padded heads, a decode with few rows uses the swap-AB kernel, which computes only the real heads.
        if self.attention.compress_ratio == 0 || self.heads == layout.padded_heads {
            dsl::when(&has_decode, || decode("attn.decode", query, attended));
            return attended;
        }
        let few_rows = BatchPredicate::row_count_at_most(DECODE_LAUNCH_ROWS, SWAPAB_MAX_TOKENS);
        dsl::when(&has_decode, || {
            dsl::when(&few_rows.negated(), || decode("attn.decode", query, attended));
            let (live_query, live_output) = (self.live_heads(query), self.live_heads(attended));
            dsl::when(&few_rows, || decode("attn.decode_swapab", live_query, live_output));
        });
        attended
    }

    // ───── DeepInfer ─────

    fn norm_rope_cast(&self, heads: u32, norm: bool, cast_format: &'static str, output: &'static str, block_size: u32) -> NormRopeCast {
        NormRopeCast { heads, rope_dim: self.geometry.model.rope_dim, norm, cast_format, output, block_size }
    }

    /// is_cut: if the batch splits here, KV was already written for all rows, so this pass skips compressed KV and index keys.
    fn deepinfer_projections(&self, layout: &DeepInferLayout, input: SublayerInput, kv_only: bool, is_cut: bool) -> Projected {
        let model = &self.geometry.model;
        let max_rows = self.geometry.max_rank_rows;
        let ratio = self.attention.compress_ratio;
        let (packed, kv_score, index_weights) = self.input_projections(true, input);
        dsl::define_parts(packed, &[("q_a", Dim::param("q_lora_rank", model.q_lora_rank)), ("kv", self.head_dim())]);
        let kv = dsl::part(packed, "kv");
        let index_key = self.index_key.map(|weight| {
            op::row_stream("attn.indexer.wk", ROWS, &[kv, weight], &[("key", vec![Dim::lit(model.index_head_dim)], DType::Bf16)])[0]
        });
        let has_decode = BatchPredicate::flag(HAS_DECODE);
        let has_prefill = BatchPredicate::has_prefill();

        // wq_b: an index source layer appends the indexer's q_b, so both are one GEMM.
        let (mut query, mut index_query, mut window_kv) = (None, None, kv);
        if !kv_only {
            // In a prefill-only batch, the rows the graph pads belong to neither segment.
            let query_down = dsl::view_with_rows(dsl::part(packed, "q_a"), SEGMENT_ROWS, "attn.kv.q_a");
            let (latent_query, _) = op::rms_norm_cast("attn.kv.q_a_norm", query_down, self.query_norm, false, max_rows);
            let latent_query = dsl::view_with_rows(latent_query, ROWS, "attn.kv.latent_query");
            let attention_width = self.query_up.shape()[0].fixed().clone();
            let index_width = self.index_query.map(|weight| weight.shape()[0].fixed().clone());
            let up_weight = match &index_width {
                None => self.query_up,
                Some(_) => op::packed("attn.wq_b.fused_weight", &[self.query_up, self.index_query.unwrap()], 0),
            };
            let raised = op::gemm("attn.wq_b", latent_query, up_weight.transposed(), GemmOutput::New);
            query = Some(match index_width {
                None => raised,
                Some(index_width) => {
                    dsl::define_parts(raised, &[("attention", attention_width), ("indexer", index_width)]);
                    index_query = Some(dsl::part(raised, "indexer"));
                    dsl::part(raised, "attention")
                }
            });
            // Window KV: prefill rows are cast to MXFP8 and back to bf16 for attention to read; decode rows go straight into the ring.
            window_kv = dsl::when(&has_prefill, || {
                op::fused_norm_rope_cast("attn.kv.window", kv, PREFILL_ROWS, &self.norm_rope_cast(1, true, "mxfp8", "cast_back", 0), max_rows)
            });
            dsl::when(&has_decode, || op::fused_norm_rope_cast("attn.kv.window_store", kv, DECODE_SEGMENT_ROWS, &self.norm_rope_cast(1, true, "mxfp8", "cache", layout.swa_ring_rows), max_rows));
        }

        let page = layout.kv_page_tokens / ratio.max(1);
        let stores = |region: &dyn Fn()| {
            let has_stored = crate::rules::batch::has_rows(stored_keys(ratio));
            if is_cut {
                dsl::when(&BatchPredicate::flag(SPLITS_AT_CUT).negated(), || dsl::when(&has_stored, region));
            } else {
                dsl::when(&has_stored, region);
            }
        };
        if let Some(kv_score) = kv_score {
            if ratio > 1 {
                let state_rows = ratio + layout.swa_ring_rows - self.attention.window_size - 1;
                let compress = || dsl::when(&has_prefill, || op::compress_state_prefill("attn.kv.compress", kv_score, PREFILL_ROWS, self.head_dim(), ratio, state_rows, max_rows));
                if is_cut {
                    dsl::when(&BatchPredicate::flag(SPLITS_AT_CUT).negated(), compress);
                } else {
                    compress();
                }
                // Decode, two launches: a row reads one fp32 [kv, score] pair and updates the state; a completed entry is written out.
                dsl::when(&has_decode, || op::repeat("attn.kv.compress_decode", 2, || {
                    let pair = [("state", vec![2 * self.head_dim()], DType::Fp32)];
                    let kv_and_score = op::approximate_view("attn.kv.kv_score_pair", kv_score, self.geometry.row(2 * self.head_dim()), DType::Fp32,
                        Approximation::Undefined("the update reads one fp32 [K/V, score] pair per row; what puts the pair together is not recorded"));
                    op::row_stream("attn.kv.compress_decode.update", DECODE_SEGMENT_ROWS, &[kv_and_score], &pair);
                }));
            }
            let output = if self.indexer.is_some() { "cache_and_norm" } else { "cache" };
            stores(&|| {
                op::fused_norm_rope_cast("attn.kv.compressed_store", kv, stored_keys(ratio), &self.norm_rope_cast(1, true, "nvfp4", output, page), max_rows);
            });
        }
        let index_query = index_query.map(|query| op::fused_norm_rope_cast("attn.kv.index_query", query, SEGMENT_ROWS, &self.norm_rope_cast(model.index_num_heads, false, "mxfp4", "quantized", 0), max_rows));
        if let Some(key) = index_key {
            stores(&|| {
                op::fused_norm_rope_cast("attn.kv.index_key_store", key, stored_keys(ratio), &self.norm_rope_cast(1, true, "mxfp4", "cache", page), max_rows);
            });
        }
        Projected { query, index_query, index_weights, window_kv }
    }

    fn deepinfer_attention(&self, layout: &DeepInferLayout, input: SublayerInput, is_cut: bool, shared_index: &mut Option<Tensor>) -> Tensor {
        let geometry = &self.geometry;
        let model = &geometry.model;
        let (max_rows, max_context) = (geometry.max_rank_rows, geometry.max_model_len);
        let ratio = self.attention.compress_ratio;
        let window = self.attention.window_size;
        let has_decode = BatchPredicate::flag(HAS_DECODE);
        let has_prefill = BatchPredicate::has_prefill();
        let projected = self.deepinfer_projections(layout, input, false, is_cut);
        let query = projected.query.expect("attention needs a query");

        // Prefill loads the context's compressed KV (and index keys) from the paged cache into one block; layers sharing it reuse it.
        let page = layout.kv_page_tokens / ratio.max(1);
        let mut prefill_kv = vec![projected.window_kv];
        dsl::when(&has_prefill, || {
            if self.kv_score.is_some() {
                prefill_kv.push(op::paged_kv_cache_load("attn.kv.compressed_load", loaded_keys(ratio), self.head_dim(), page, page, "nvfp4", max_context));
            }
            if self.index_key.is_some() {
                op::paged_kv_cache_load("attn.kv.index_key_load", loaded_keys(ratio), Dim::lit(model.index_head_dim), page, page, "mxfp4", max_context);
            }
        });

        let selected = self.indexer.as_ref().map(|indexer| {
            let schedule = ChunkedIndexerSchedule {
                candidate_topk_blocks: model.candidate_topk_blocks,
                candidate_block_size: model.candidate_block_size,
                builds_candidate_schedule: self.kind.candidate_metadata,
                builds_paged_schedule: self.kind.paged_metadata,
                decode_rows_per_request: layout.decode_rows_per_request,
                kv_page_tokens: layout.kv_page_tokens,
            };
            op::chunked_token_indexer("attn.indexer", projected.index_query.unwrap(), projected.index_weights.unwrap(), indexer, &schedule, DECODE_LAUNCH_ROWS)
        });
        let blocks = CandidateBlocks { topk_blocks: model.candidate_topk_blocks, block_size: model.candidate_block_size / ratio.max(1) };
        if self.kind.candidate_metadata {
            // Valid candidate lengths: the decode and prefill segments' rows in one call.
            op::candidate_compact_lens("attn.kv.candidate_lens", SEGMENT_ROWS, blocks, max_rows);
        }
        let selected = selected.map(|index| {
            if self.kind.attention.candidate != CandidateRole::Consumer {
                return index;
            }
            let chunk_rows = op::compound::chunked_token_indexer::chunk_rows(blocks.topk_blocks * blocks.block_size);
            op::candidate_index_restore("attn.kv.candidate_restore", index, PREFILL_ROWS, DECODE_SEGMENT_ROWS, blocks, chunk_rows, max_rows)
        });

        let index = self.topk_index(selected, shared_index);
        let attended = self.output_buffer(query);

        // Prefill: read each request's window, write the new rows back, build the index, then one attention call.
        dsl::when(&has_prefill, || {
            let copied = op::row_stream("attn.kv.window_copy", PREFILL_ROWS, &[projected.window_kv], &[("kv", vec![self.head_dim()], DType::Bf16)])[0];
            prefill_kv.push(op::paged_kv_cache_load("attn.kv.window_load", WINDOW_KEYS, self.head_dim(), layout.swa_ring_rows, window, "mxfp8", max_context));
            op::paged_kv_cache_store("attn.kv.window_ring_store", copied, PREFILL_ROWS, layout.swa_ring_rows, "mxfp8", max_rows);
            if self.builds_window_index {
                op::expand_swa_index("attn.kv.window_index", PREFILL_ROWS, window, max_rows);
            }
            let index = index.map(|index| op::kv_index_cat("attn.kv.index_cat", index, PREFILL_ROWS, window, max_rows));
            op::sparse_mla_norm_rope_cast_prefill("attn.prefill", query, &prefill_kv, index, &self.attention, self.output_groups, max_rows, max_context, attended);
        });
        dsl::when(&has_decode, || {
            if let Some(index) = selected {
                let block_entries = self.block_table_entries();
                op::row_stream("attn.kv.convert_index", DECODE_SEGMENT_ROWS, &[index, block_entries], &[("slots", vec![Dim::lit(self.attention.index_topk)], DType::Fp32)]);
            }
            op::compressed_sparse_mla_decode("attn.decode", query, index, &self.attention, attended);
        });
        attended
    }
}
