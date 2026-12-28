//! 残差流的边界（mHC）和 attention 子层：滑窗 KV、压缩 KV、token indexer。
//!
//! 两个引擎的发射不同，但张量和先后相同：投影 → 写 KV → indexer 选 top-k → 稀疏 attention → 分组输出投影。
//! vLLM 把更多小的一段放到旁边的 stream；DeepInfer 只有输入投影这样排，prefill 和 decode 各走各的 kernel。

use crate::unison::model::deepseek_v41::config::{DeepseekV41ModelCfg, LayerKind};
use crate::unison::op::compound::deepseek_v41_indexer::DeepseekV41CandidateRole;
use crate::timing::bridge::DType;
use crate::timing::kernels::compressed_sparse_mla_rope_cast::SWAPAB_MAX_TOKENS;
use crate::timing::kernels::mega_mhc::SF_LAYOUT_GEMM;
use crate::timing::Dim;
use crate::unison::batch::{BatchPredicate, RowCountSource};
use crate::unison::config_constants::ConfigConstants;
use crate::unison::dsl::{self, Approximation, AsyncStream, Extent, Tensor};
use crate::unison::op::{
    self, AllReducePath, CandidateBlocks, ChunkedIndexerSchedule, CommunicationGroup, CompressedTokenIndexer, GemmOutput, NormRopeCast, PrefillChunkPlanner,
    WindowedSparseMla, MhcBoundary, MhcMix, StreamUpdate,
};
use crate::unison::model::deepseek_v41::config::MULTI_STREAM_GEMM_TOKEN_THRESHOLD;
use crate::unison::model::deepseek_v41::config::{DeepseekV41AttentionEntry, DeepseekV41IndexRole};

use super::batch::{loaded_keys, stored_keys, AUX_STREAM, DECODE_LAUNCH_ROWS, DECODE_SEGMENT_ROWS, HAS_DECODE, MHC_OVERLAP, PREFILL_ROWS, SEGMENT_ROWS, SPLITS_AT_CUT, WINDOW_KEYS};

pub const ROWS: RowCountSource = RowCountSource::PaddedTokens;
pub const MHC_STREAM: AsyncStream = AsyncStream::new("mhc");
const COMPRESSOR_STREAM: AsyncStream = AsyncStream::new("compressor");
const INDEXER_STREAM: AsyncStream = AsyncStream::new("indexer");

/// 量化 cache 里一条记录的字节数：滑窗 MXFP8 不经过这里；压缩 KV 是 NVFP4，index key 是 FP8 加一个 fp32 scale。
const COMPRESSED_RECORD_BYTES: u32 = 288;
const INDEX_KEY_SCALE_BYTES: u32 = 4;

/// 在旁边 stream 上跑的一段的串行副本：调用名加这个后缀。
pub const SERIAL: &str = ".serial";

/// vLLM 的物理约定（kernel 的 padding、页大小）。
#[derive(Clone, Copy, Debug)]
pub struct VllmLayout {
    pub padded_heads: u32,
    pub swa_page_rows: u32,
    pub kv_block_size: u32,
    /// ratio 1 的 index 页放几个 key（kernel 支持的上限）。
    pub ratio1_index_page_keys: u32,
    pub prefill_chunk_size: u32,
    /// 反事实开关：旁边 stream 上的活全部串行。
    pub serialize_streams: bool,
}

/// DeepInfer 的 cache 布局和每步的 schedule。
#[derive(Clone, Copy, Debug)]
pub struct DeepInferLayout {
    pub kv_page_tokens: u32,
    /// 一个请求的滑窗环：窗口加回退的行。
    pub swa_ring_rows: u32,
    pub decode_rows_per_request: u32,
}

#[derive(Clone, Copy, Debug)]
pub enum EngineLayout {
    Vllm(VllmLayout),
    DeepInfer(DeepInferLayout),
}

/// 各层共用的宽度和部署上限。
#[derive(Clone, Debug)]
pub struct Geometry {
    pub model: DeepseekV41ModelCfg,
    pub hidden: Dim,
    pub hc: Dim,
    /// attention 和 dense 投影切几份。
    pub tensor_parallel: CommunicationGroup,
    /// 一个 rank 一步最多多少行。
    pub max_rank_rows: u32,
    pub max_model_len: u32,
    pub max_num_batched_tokens: u32,
    pub engine: EngineLayout,
    /// 只写进录制的数学常数。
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

    /// 旁边的 stream 可以用。
    pub fn has_streams(&self) -> bool {
        self.vllm().is_some_and(|layout| !layout.serialize_streams)
    }

    pub fn all_reduce(&self, name: &str, value: Tensor) -> Tensor {
        if self.tensor_parallel.rank_count == 1 {
            return value;
        }
        op::tensor_parallel_all_reduce(name, value, AllReducePath::FusionThenNccl { max_rows: self.max_rank_rows }, self.tensor_parallel)
    }
}

/// 一段在 stream 上的活。gate 成立时和 main 同时跑，否则等 main 跑完再串行跑；stream 关掉时总是串行。
/// 返回 main 的输出和每段的输出。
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

// ───────────────────────── 残差流 ─────────────────────────

/// 残差流：hc 路 bf16 的流 [rows, hc, hidden]，和下一次混合要用的 fp32 系数 [rows, hc·(2 + hc)]（pre、post 各 hc 个，res hc×hc 个）。
/// pending 是上一个子层的输出，还没写回流（写回和下一个子层的 pre 融合在一起）。
#[derive(Clone, Copy)]
pub struct ResidualStream {
    pub streams: Tensor,
    pub mixes: Tensor,
    pub pending: Tensor,
    /// 最近的 index source 层选出的下标，后面不自己选的压缩层都读它。
    pub selected_index: Option<Tensor>,
}

/// 子层的输入：bf16，和 DeepInfer 的边界 kernel 同时写出的 MXFP8。
#[derive(Clone, Copy)]
pub struct SublayerInput {
    pub bf16: Tensor,
    pub mxfp8: Tensor,
}

impl SublayerInput {
    /// vLLM：量化并在下游的 GEMM 里。
    pub fn quantized_downstream(name: &str, bf16: Tensor) -> Self {
        SublayerInput { bf16, mxfp8: op::quantized_by_consumer(&format!("{name}.mxfp8"), bf16, DType::Mxfp8E4m3) }
    }
}

impl Geometry {
    pub fn stream_row(&self) -> Vec<Dim> {
        vec![self.hc.clone(), self.hidden.clone()]
    }

    /// 一个子层边界的 mHC 权重。checkpoint 里投影的 dtype 没有核对。
    pub fn mhc_boundary(&self, layer_prefix: &str, sublayer: &str, norm_name: &str) -> MhcBoundary {
        MhcBoundary::declare(layer_prefix, sublayer, norm_name, &self.hc, &self.hidden, None, &self.constants, StreamUpdate::InPlace)
    }

    fn mix_width(&self) -> Dim {
        Dim::lit(self.model.hc_mult * (2 + self.model.hc_mult))
    }

    /// embedding 的输出铺成 hc 路。
    pub fn open_stream(&self, embedded: Tensor) -> ResidualStream {
        let streams = op::row_stream("attn.entry.hc_expand", ROWS, &[embedded], &[("streams", self.stream_row(), embedded.dtype())])[0];
        let mixes = match self.engine {
            // 第一层自己的 pre 写它（[`Self::standalone_pre`]）。
            EngineLayout::Vllm(_) => self.unwritten_mixes(),
            EngineLayout::DeepInfer(_) => self.omitted_mixes("attn.entry.first_mixes", &[embedded],
                "fills the pre coefficients the first layer mixes with: one for path 0, zero for the others"),
        };
        ResidualStream { streams, mixes, pending: embedded, selected_index: None }
    }

    /// 混合系数由边界 kernel 原地写；融合的 kernel 里它不单独列成输出。
    pub fn unwritten_mixes(&self) -> Tensor {
        let mixes = dsl::uninitialized_activation("mhc.mixes", self.row(self.mix_width()), DType::Fp32, false);
        self.define_mix_parts(mixes);
        mixes
    }

    /// 系数由一次没录的发射写。
    pub fn omitted_mixes(&self, name: &str, reads: &[Tensor], what: &'static str) -> Tensor {
        let mixes = dsl::omitted_writer(name, reads, self.row(self.mix_width()), DType::Fp32, what);
        self.define_mix_parts(mixes);
        mixes
    }

    pub fn define_mix_parts(&self, mixes: Tensor) {
        let hc = self.model.hc_mult;
        dsl::define_parts(mixes, &[("pre", Dim::lit(hc)), ("post", Dim::lit(hc)), ("res", Dim::lit(hc * hc))]);
    }

    /// 不融合的 post：写回流。返回写好的流。
    pub fn standalone_post(&self, name: &str, rows: RowCountSource, stream: &ResidualStream) -> Tensor {
        match self.engine {
            EngineLayout::Vllm(_) => op::row_stream(name, rows, &[stream.streams, stream.pending], &[("streams", self.stream_row(), stream.streams.dtype())])[0],
            EngineLayout::DeepInfer(_) => {
                let streams = dsl::view_with_rows(stream.streams, rows, &format!("{name}.streams"));
                op::mhc_post(name, stream.pending, streams, dsl::view_with_rows(stream.mixes, rows, &format!("{name}.mixes")));
                streams
            }
        }
    }

    /// 不融合的 pre：从流混出子层输入（含 norm）。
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
                let weight = norm_weight.expect("DeepInfer 的 pre 之后单独做 norm");
                let (mxfp8, bf16) = op::rms_norm_cast(&format!("{prefix}.attn_norm"), mixed, weight, true, max_rows);
                SublayerInput { bf16: bf16.expect("要了 bf16"), mxfp8 }
            }
        }
    }

    /// 两个子层之间的边界：一般是一次融合的 post + pre；小批次的 FULL graph 里 vLLM 把它拆开：post 和混出输入在主 stream 上，
    /// 下一次的混合系数（[`next_mixes`](Self::next_mixes)）在旁边的 stream 上和整个子层同时算。
    pub fn enter(&self, prefix: &str, stream: &mut ResidualStream, boundary: &MhcBoundary, scale_layout: &str) -> SublayerInput {
        if self.vllm().is_none() {
            let (bf16, mxfp8) = op::mega_mhc(&format!("{prefix}.entry.mega_mhc"), stream.pending, stream.streams, stream.mixes, scale_layout);
            return SublayerInput { bf16, mxfp8 };
        }
        let overlap = BatchPredicate::flag(MHC_OVERLAP);
        // 系数打包在 stream.mixes 一块里，边界 kernel 原地换成新的（见 [`unwritten_mixes`](Self::unwritten_mixes)），所以不接 op 返回的新系数。
        let mix = MhcMix { post: dsl::part(stream.mixes, "post"), comb: dsl::part(stream.mixes, "res") };
        let fused = dsl::when(&overlap.negated(), || op::mhc_fused_post_pre_rms_norm(&format!("{prefix}.entry.mhc_fused"), stream.pending, stream.streams, mix, boundary).1);
        let split = dsl::when(&overlap, || {
            op::mhc_terminal_post(&format!("{prefix}.mhc_overlap.post"), stream.pending, stream.streams, mix, StreamUpdate::InPlace);
            op::row_stream(&format!("{prefix}.mhc_overlap.pre_input"), ROWS, &[stream.streams, stream.mixes], &[("output", vec![self.hidden.clone()], DType::Bf16)])[0]
        });
        SublayerInput::quantized_downstream(prefix, dsl::select(&overlap, split, fused, &format!("{prefix}.input")))
    }

    /// 拆开的边界里另算的混合系数。
    pub fn next_mixes(&self, prefix: &str, stream: &ResidualStream, boundary: &MhcBoundary) {
        dsl::when(&BatchPredicate::flag(MHC_OVERLAP), || op::mhc_pre_rms_norm(&format!("{prefix}.mhc_overlap.coefficients"), stream.streams, boundary));
    }

    /// 边界和它后面的子层，混合系数在旁边。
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

// ───────────────────────── attention ─────────────────────────

pub struct AttentionBlock {
    geometry: Geometry,
    kind: LayerKind,
    heads: u32,
    output_groups: u32,
    attention: WindowedSparseMla,
    indexer: Option<CompressedTokenIndexer>,
    /// 这一层建本步的滑窗索引（DeepInfer：第一层，和 replay 之后行变少的 cut 层）。
    builds_window_index: bool,
    /// 入口边界；norm 是子层输入的 RMSNorm 权重。
    mhc: MhcBoundary,
    query_norm: Tensor,
    kv_norm: Tensor,
    /// q_a 和 kv 拼成一个权重。
    query_kv_down: Tensor,
    query_up: Tensor,
    kv_score: Option<Tensor>,
    index_weights: Option<Tensor>,
    index_key: Option<Tensor>,
    index_query: Option<Tensor>,
    output_down: Tensor,
    output_up: Tensor,
}

/// 写进 cache 的一遍投影之后，attention 还要用的。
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

    /// 这个子层。after_engram 是 Engram 块已经混好的输入（那种层没有自己的入口）。输出留在 stream.pending。
    pub fn forward(&self, stream: &mut ResidualStream, after_engram: Option<SublayerInput>, is_cut: bool) {
        let mut selected_index = stream.selected_index;
        stream.pending = self.with_entry(stream, after_engram, |input| self.attend(input, is_cut, &mut selected_index));
        stream.selected_index = selected_index;
    }

    /// cut 层对全部行只写 KV：入口、投影、写 cache，不做 attention。残差流不往下走。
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
            DeepseekV41AttentionEntry::AfterEngram => body(after_engram.expect("Engram 层的输入由 Engram 块给")),
            DeepseekV41AttentionEntry::FusedPostPre => self.geometry.boundary("attn", stream, &self.mhc, SF_LAYOUT_GEMM, body),
        }
    }

    /// shared_index 是前面的层选出的下标；自己选的层换成自己的。
    fn attend(&self, input: SublayerInput, is_cut: bool, shared_index: &mut Option<Tensor>) -> Tensor {
        let attended = match self.geometry.engine {
            EngineLayout::Vllm(layout) => self.vllm_attention(&layout, input, shared_index),
            EngineLayout::DeepInfer(layout) => self.deepinfer_attention(&layout, input, is_cut, shared_index),
        };
        // attention 的 epilogue 写出 MXFP8。
        let live = op::quantized_by_producer("attn.output.mxfp8", self.live_heads(attended), DType::Mxfp8E4m3);
        let grouped = op::dsa::batched_gemm("attn.wo_a", live, self.output_down);
        let output = op::gemm("attn.wo_b", grouped, self.output_up.transposed(), GemmOutput::New);
        self.geometry.all_reduce("attn.tp_all_reduce", output)
    }

    /// 补齐到 padded_heads 的一行里，前面 heads 个真实的头。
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

    /// 压缩层读的下标：自己选的，或前面最近的 index source 层选的（整步共用的一块缓冲）。
    fn topk_index(&self, selected: Option<Tensor>, shared_index: &mut Option<Tensor>) -> Option<Tensor> {
        if selected.is_some() {
            *shared_index = selected;
        }
        (self.attention.compress_ratio > 0).then(|| shared_index.expect("压缩层前面要有 index source 层"))
    }

    /// prefill 和 decode 的请求各写自己的行。
    fn output_buffer(&self, query: Tensor) -> Tensor {
        dsl::uninitialized_activation("attn.output", query.shape(), self.attention.output_dtype, false)
    }

    /// 每行选中的下标所在的块的表项。引擎在模型前备好；投机的部署里那次发射记在 `plumbing.preprocess.gather_block_tables`。
    fn block_table_entries(&self) -> Tensor {
        dsl::input_port("attn.block_table_entries", self.geometry.row(self.attention.index_topk), DType::Fp32, false)
    }

    /// 投影：fused_wqa_wkv；行少时 compressor 的 kv_score 和 indexer 的每头权重各在一条 stream 上和它同时跑。两个引擎都这样排
    /// （原 arch 对 DeepInfer 也用这条规则）。返回 ([q_a | kv], kv_score, 每头权重)。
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

        // q_a 和 kv 各一半一起 norm；q_a 直接写成 wq_b 要的 MXFP8。
        let query_rank = Dim::param("q_lora_rank", model.q_lora_rank);
        let normed = op::row_stream("attn.qk_rmsnorm", ROWS, &[packed, self.query_norm, self.kv_norm], &[("normed", vec![packed.last_dim()], DType::Bf16)])[0];
        dsl::define_parts(normed, &[("q_a", query_rank), ("kv", self.head_dim())]);
        let latent_query = op::quantized_by_producer("attn.q_a.mxfp8", dsl::part(normed, "q_a"), DType::Mxfp8E4m3);
        let kv = dsl::part(normed, "kv");

        // 写 cache：compressor 存状态、插压缩行在 aux stream 上，和 q_b、滑窗插入、indexer 准备同时跑。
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
        let query = projected.query.expect("attention 要 query");
        let top_k = self.attention.index_topk;
        let selected = self.indexer.as_ref().map(|indexer| {
            let kv_block = if indexer.compress_ratio == 1 { layout.ratio1_index_page_keys } else { layout.kv_block_size };
            op::paged_token_indexer("attn.indexer", projected.index_query.unwrap(), projected.index_weights.unwrap(), indexer, kv_block / indexer.compress_ratio)
        });
        let has_decode = BatchPredicate::flag(HAS_DECODE);
        let index = self.topk_index(selected, shared_index);
        if let Some(local_index) = index {
            // 局部下标加它们的块表项 → 全局槽位号，每行另写一个长度。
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
        // 压缩层、query 真有补齐的头时，行数少的 decode 换成 swap-AB 的 kernel，它只算真实的头。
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

    /// kv_written：cut 层对全部行写过 KV 了，这一遍不再写压缩 KV 和 index key。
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

        // wq_b：index source 层把 indexer 的 q_b 拼在后面，一次 GEMM。
        let (mut query, mut index_query, mut window_kv) = (None, None, kv);
        if !kv_only {
            // 只有 prefill 时，graph 补齐的行不在任何一段里。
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
            // 滑窗 KV：prefill 行转 MXFP8 再转回 bf16 给 attention 读，decode 行直接写进环。
            window_kv = dsl::when(&has_prefill, || {
                op::fused_norm_rope_cast("attn.kv.window", kv, PREFILL_ROWS, &self.norm_rope_cast(1, true, "mxfp8", "cast_back", 0), max_rows)
            });
            dsl::when(&has_decode, || op::fused_norm_rope_cast("attn.kv.window_store", kv, DECODE_SEGMENT_ROWS, &self.norm_rope_cast(1, true, "mxfp8", "cache", layout.swa_ring_rows), max_rows));
        }

        let page = layout.kv_page_tokens / ratio.max(1);
        let stores = |region: &dyn Fn()| {
            let has_stored = super::batch::has_rows(stored_keys(ratio));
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
                // decode：每行一对 fp32 [kv, score] 进、更新状态，写满的一条出，两次发射。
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
        let query = projected.query.expect("attention 要 query");

        // prefill 把整个上下文的压缩 KV（和 index key）从分页 cache 读成连续的一块，后面共用它的层不再读。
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
            // 候选的有效长度：decode 段和 prefill 段的行合成一次。
            op::candidate_compact_lens("attn.kv.candidate_lens", SEGMENT_ROWS, blocks, max_rows);
        }
        let selected = selected.map(|index| {
            if self.kind.attention.candidate != DeepseekV41CandidateRole::Consumer {
                return index;
            }
            let chunk_rows = crate::unison::op::compound::deepseek_v41_deepinfer_indexer::chunk_rows(blocks.topk_blocks * blocks.block_size);
            op::candidate_index_restore("attn.kv.candidate_restore", index, PREFILL_ROWS, DECODE_SEGMENT_ROWS, blocks, chunk_rows, max_rows)
        });

        let index = self.topk_index(selected, shared_index);
        let attended = self.output_buffer(query);

        // prefill：读出每个请求的滑窗、写回新的行，拼好索引，一次 attention。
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
