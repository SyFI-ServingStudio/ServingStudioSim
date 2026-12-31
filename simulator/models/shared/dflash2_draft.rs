//! The DFlash2 block-parallel proposer, as one TP rank sees it.
//!
//! One forward computes a whole block: each request's bonus position plus draft_tokens open positions attend, non-causally, to its context:
//! - context KV: from all of the target's rows this iteration, several layers' hidden states become every draft layer's key / value;
//! - num_draft_layers identical layers, on draft_tokens + 1 rows per request;
//! - selector: picks candidates at the draft positions and scores transitions between candidates of adjacent positions.
//!
//! These have different row counts, so the deployment gives each rank's batch three named batches ([`draft_batches`]). TP splits heads,
//! FFN width and vocabulary, with an all-reduce after each sublayer (none at TP 1). When the target is DP, each rank runs its own draft
//! and the slowest sets the wall time, so one `per_rank` region covers all layers; TP ranks are identical and one is recorded. Some
//! kinds use other backends than the target's, set by call name ([`Dflash2Draft::add_backends`]).

pub mod checkpoint;

use contract::SpeculativeArchGroupInput;
use kernel::bridge::DType;
use kernel::kernels::{
    FlashinferAttnRectSpec, GroupedConvResidualRmsNormSpec, KvCacheAppendSpec, LayeredKvNormRopeCacheWriteSpec, LogitsTopkSpec,
    QkNormRopeFp8KvWriteSpec,
};
use kernel::{BackendDefaults, Dim};
use language::batch::{BatchPredicate, IterationBatch, RowCountSource};
use language::dsl::{self, Approximation, Extent, Tensor};
use op::block_sparse_attention::qk_norm_rope_fp8_kv_write;
use op::{self, AttentionHeads, CommunicationGroup, BlockGroupedConv, BlockQueryKv, Candidate, GemmOutput, PagedKvCache, VarlenAttentionHeads};
use crate::dflash2_draft::checkpoint::Dflash2Checkpoint;

const DTYPE: DType = DType::Bf16;
/// The page size the fused KV-write kernels were measured at (per-layer writes use the cache's block size).
const FUSED_WRITE_PAGE_TOKENS: u32 = 16;

/// All of the target's rows this iteration.
const CONTEXT_BATCH: &str = "draft_context";
/// draft_tokens + 1 query rows for each of the iteration's requests; the context is each request's length at the iteration's end.
const QUERY_BATCH: &str = "draft_query";
/// draft_tokens rows per request.
const SELECTOR_BATCH: &str = "draft_selector";

/// Adds the draft's three named batches to a rank's batch.
pub fn draft_batches(rank_batch: IterationBatch, group: &SpeculativeArchGroupInput, draft_tokens: u32) -> IterationBatch {
    let scheduled = IterationBatch::from_speculative_group(group);
    let with_rows = |rows: u32| IterationBatch { token_count: rows, padded_token_count: rows, ..scheduled.clone() };
    let request_count = scheduled.request_count;
    rank_batch
        .with_named_batch(CONTEXT_BATCH, with_rows(scheduled.token_count))
        .with_named_batch(QUERY_BATCH, with_rows(request_count * (draft_tokens + 1)))
        .with_named_batch(SELECTOR_BATCH, with_rows(request_count * draft_tokens))
}

struct DraftLayer {
    input_norm: Tensor,
    attn_conv_projection: Tensor,
    qkv_proj: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
    o_proj: Tensor,
    post_attn_norm: Tensor,
    mlp_conv_projection: Tensor,
    gate_up_proj: Tensor,
    down_proj: Tensor,
    intermediate: Dim,
}

pub struct Dflash2Draft {
    aux_hidden_fc: Tensor,
    hidden_norm: Tensor,
    fused_kv_proj: Tensor,
    /// Every layer's k norm weight [layers, head_dim].
    context_k_norm: Tensor,
    layers: Vec<DraftLayer>,
    /// The norm after the last layer's MLP. Priced only when the convolution finish fuses the norm.
    output_norm: Tensor,
    lm_head: Tensor,
    hidden_projection: Tensor,
    tensor_parallel: CommunicationGroup,
    num_aux_layers: u32,
    hidden: Dim,
    heads: AttentionHeads,
    cache: PagedKvCache,
    conv: BlockGroupedConv,
    selector_rank: u32,
    selector_top_k: u32,
    sliding_window: u32,
    chain: Dflash2DraftChain,
}

impl Dflash2Draft {
    /// tensor_parallel is the group of ranks that splits this draft; rank_count 1 does not split it.
    /// cache_dtype is that of the draft's own KV cache.
    pub fn new(checkpoint: &Dflash2Checkpoint, tensor_parallel: CommunicationGroup, draft_tokens: u32, sliding_window: u32, cache_dtype: DType,
        chain: &Dflash2DraftChain) -> Self {
        let hidden = Dim::param("dflash2_hidden", checkpoint.hidden_dim);
        let per_rank = |name: &'static str, value: u32| Dim::param(name, value) / Dim::param("draft_tp", tensor_parallel.rank_count);
        let heads = AttentionHeads {
            query_heads: per_rank("dflash2_qo_heads", checkpoint.num_qo_heads),
            kv_heads: per_rank("dflash2_kv_heads", checkpoint.num_kv_heads),
            head_dim: Dim::param("dflash2_head_dim", checkpoint.head_dim),
        };
        let intermediate = per_rank("dflash2_intermediate", checkpoint.intermediate_dim);
        let vocab = per_rank("dflash2_vocab", checkpoint.vocab_size);
        let (query_width, kv_width) = (heads.query_heads.clone() * heads.head_dim.clone(), heads.kv_heads.clone() * heads.head_dim.clone());
        // One coefficient per tap per channel group, one set each for the prepare and finish convolutions.
        let conv_coefficients = Dim::lit(2 * checkpoint.conv_taps * (checkpoint.hidden_dim / checkpoint.conv_group_size));
        let weight = |name: &str, shape: Vec<Dim>| dsl::parameter(&format!("dflash2.{name}.weight"), shape, DTYPE);
        Dflash2Draft {
            aux_hidden_fc: weight("aux_hidden_fc", vec![hidden.clone(), checkpoint.num_aux_layers * hidden.clone()]),
            hidden_norm: weight("hidden_norm", vec![hidden.clone()]),
            fused_kv_proj: weight("fused_kv_proj", vec![2 * checkpoint.num_draft_layers * kv_width.clone(), hidden.clone()]),
            context_k_norm: weight("context_k_norm", vec![Dim::lit(checkpoint.num_draft_layers), heads.head_dim.clone()]),
            layers: (0..checkpoint.num_draft_layers).map(|layer| {
                let weight = |name: &str, shape: Vec<Dim>| weight(&format!("layers.{layer}.{name}"), shape);
                DraftLayer {
                    input_norm: weight("input_norm", vec![hidden.clone()]),
                    attn_conv_projection: weight("attn_conv_projection", vec![conv_coefficients.clone(), hidden.clone()]),
                    qkv_proj: weight("qkv_proj", vec![query_width.clone() + 2 * kv_width.clone(), hidden.clone()]),
                    q_norm: weight("q_norm", vec![heads.head_dim.clone()]),
                    k_norm: weight("k_norm", vec![heads.head_dim.clone()]),
                    o_proj: weight("o_proj", vec![hidden.clone(), query_width.clone()]),
                    post_attn_norm: weight("post_attn_norm", vec![hidden.clone()]),
                    mlp_conv_projection: weight("mlp_conv_projection", vec![conv_coefficients.clone(), hidden.clone()]),
                    gate_up_proj: weight("gate_up_proj", vec![2 * intermediate.clone(), hidden.clone()]),
                    down_proj: weight("down_proj", vec![hidden.clone(), intermediate.clone()]),
                    intermediate: intermediate.clone(),
                }
            }).collect(),
            output_norm: weight("output_norm", vec![hidden.clone()]),
            lm_head: weight("lm_head", vec![vocab, hidden.clone()]),
            hidden_projection: weight("selector.hidden_projection", vec![Dim::lit(checkpoint.selector_rank), hidden.clone()]),
            tensor_parallel,
            num_aux_layers: checkpoint.num_aux_layers,
            hidden,
            cache: PagedKvCache { dtype: cache_dtype, block_size: 64, layout: "NHD".into(), scale_granularity: "tensor".into() },
            heads,
            conv: BlockGroupedConv { group_size: checkpoint.conv_group_size, taps: checkpoint.conv_taps, block_len: draft_tokens + 1 },
            selector_rank: checkpoint.selector_rank,
            selector_top_k: checkpoint.selector_top_k,
            sliding_window,
            chain: chain.clone(),
        }
    }

    /// Bytes per token of one request in the draft cache (key and value of all layers, summed over the TP ranks).
    pub fn kv_bytes_per_token(&self) -> u64 {
        u64::from(self.tensor_parallel.rank_count * self.num_layers() * 2 * self.heads.kv_heads.get() * self.heads.head_dim.get() * self.cache.dtype.size_bytes())
    }

    pub fn kv_dtype(&self) -> DType {
        self.cache.dtype
    }

    fn num_layers(&self) -> u32 {
        self.layers.len() as u32
    }

    /// Adds the draft's backends: by call name for gemm and RMSNorm, kinds the target runs on other backends; by kind for draft-only kinds.
    pub fn add_backends(chain: &Dflash2DraftChain, backends: BackendDefaults) -> BackendDefaults {
        let gemms = ["aux_hidden_fc", "fused_kv_proj", "attn_conv_projection", "qkv_proj", "o_proj", "mlp_conv_projection", "gate_up_proj", "down_proj", "lm_head",
            "hidden_projection", "edge_scores"];
        // A fused norm is not recorded on its own, so it has no entry.
        let mut norms = vec!["hidden_norm"];
        if !chain.context_kv_store {
            norms.push("grouped_k_norm");
        }
        if !chain.qk_norm_rope_kv_write {
            norms.extend(["q_norm", "k_norm"]);
        }
        let residual_norms: &[&str] = if chain.conv_residual_norm { &[] } else { &["input_add_rms_norm", "post_attn_add_rms_norm"] };
        let backends = residual_norms.iter().fold(backends, |backends, name| backends.call(&format!("dflash2.{name}"), &["vllm_cuda"]));
        let backends = gemms.iter().fold(backends, |backends, name| backends.call(&format!("dflash2.{name}"), &["torch_linear"]));
        norms.iter().fold(backends, |backends, name| backends.call(&format!("dflash2.{name}"), &["flashinfer"]))
            .call("dflash2.silu_and_mul", &["vllm_cuda"])
            .kind::<KvCacheAppendSpec>(&["vllm_cuda"])
            .kind::<LayeredKvNormRopeCacheWriteSpec>(&["vllm_triton"])
            .kind::<QkNormRopeFp8KvWriteSpec>(&["triton"])
            .kind::<GroupedConvResidualRmsNormSpec>(&["vllm_triton"])
            .kind::<FlashinferAttnRectSpec>(&chain.attention.backends())
            .kind::<LogitsTopkSpec>(&["flashinfer", "torch"])
    }

    /// One rank's whole draft (called inside `dsl::per_rank_with_local_batch` under DP). target_hidden is the target's activation: the
    /// draft reads a few middle layers' hidden states, and this only records the dependency (a target whose engine copies them records those launches itself). A rank
    /// without requests writes zero. Returns the transition scores between candidates.
    pub fn forward(&self, target_hidden: Tensor) -> Tensor {
        let has_rows = BatchPredicate::row_count_at_most(RowCountSource::Tokens, 0).negated();
        let rows = |width: Dim| vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(width)];
        let aux_hidden = dsl::on_batch(CONTEXT_BATCH, || {
            let aux_hidden = op::approximate_view("dflash2.aux_hidden", target_hidden, rows(self.num_aux_layers * self.hidden.clone()), DTYPE,
                Approximation::Undefined("the draft reads the hidden states of several target layers side by side; only the dependency on the target is recorded"));
            dsl::when(&has_rows, || self.write_context_kv(aux_hidden));
            aux_hidden
        });
        // The block's input: embeddings of the bonus token and the masks, not priced.
        let hidden = dsl::on_batch(QUERY_BATCH, || {
            let hidden = op::approximate_view("dflash2.query_embedding", aux_hidden, rows(self.hidden.clone()), DTYPE,
                Approximation::Undefined("the block starts from the embeddings of the bonus token and the mask tokens; that lookup is not recorded"));
            dsl::when(&has_rows, || (0..self.layers.len()).fold(hidden, |hidden, index| dsl::in_layer(index, || self.draft_layer(index, hidden))))
        });
        // One row fewer per block: only the positions to guess select candidates.
        dsl::on_batch(SELECTOR_BATCH, || {
            let selected = dsl::view_with_rows(hidden, RowCountSource::Tokens, "dflash2.selected_rows");
            dsl::when(&has_rows, || self.select_candidates(selected))
        })
    }

    fn write_context_kv(&self, aux_hidden: Tensor) {
        let hidden = op::gemm("dflash2.aux_hidden_fc", aux_hidden, self.aux_hidden_fc.transposed(), GemmOutput::New);
        let hidden = op::rms_norm("dflash2.hidden_norm", hidden, self.hidden_norm, None);
        // One gemm computes every layer's key and value.
        let key_value = op::gemm("dflash2.fused_kv_proj", hidden, self.fused_kv_proj.transposed(), GemmOutput::New);
        if self.chain.context_kv_store {
            return op::layered_kv_norm_rope_cache_write("dflash2.layered_store", key_value, self.context_k_norm, self.num_layers(), &self.heads, self.cache.dtype, FUSED_WRITE_PAGE_TOKENS);
        }
        let layer_kv_width = self.heads.kv_heads.clone() * self.heads.head_dim.clone();
        let kv_width = self.num_layers() * layer_kv_width.clone();
        let layer_major = op::elementwise("dflash2.layer_major_transpose", &[key_value], vec![key_value.last_dim()], DTYPE);
        let value_parts: Vec<String> = (0..self.layers.len()).map(|layer| format!("value{layer}")).collect();
        let parts: Vec<(&str, Dim)> = [("key", kv_width.clone())].into_iter().chain(value_parts.iter().map(|part| (part.as_str(), layer_kv_width.clone()))).collect();
        dsl::define_parts(layer_major, &parts);
        let key = op::per_head_rms_norm("dflash2.grouped_k_norm", dsl::part(layer_major, "key"), self.context_k_norm);
        // RoPE reads the key and an equally large cos/sin and writes the key back; one profiled row is one layer's key.
        let layer_key_bytes = layer_kv_width.get() * DTYPE.size_bytes();
        let key = op::elementwise_in_units("dflash2.fused_rope", &[key, key], vec![kv_width], DTYPE, (2 * layer_key_bytes, layer_key_bytes));
        let key_parts: Vec<String> = (0..self.layers.len()).map(|layer| format!("key{layer}")).collect();
        dsl::define_parts(key, &key_parts.iter().map(|part| (part.as_str(), layer_kv_width.clone())).collect::<Vec<_>>());
        for (index, (key_part, value_part)) in key_parts.iter().zip(&value_parts).enumerate() {
            dsl::in_layer(index, || self.append_kv("dflash2.context_kv_append", dsl::part(key, key_part), dsl::part(layer_major, value_part)));
        }
    }

    fn append_kv(&self, name: &str, key: Tensor, value: Tensor) {
        let AttentionHeads { query_heads, kv_heads, head_dim } = self.heads.clone();
        op::kv_cache_append(name, key, value, &VarlenAttentionHeads { query_heads, kv_heads, value_head_dim: head_dim.clone(), head_dim }, &self.cache);
    }

    fn draft_layer(&self, index: usize, residual: Tensor) -> Tensor {
        let layer = &self.layers[index];
        let kv_width = self.heads.kv_heads.clone() * self.heads.head_dim.clone();
        let query_width = self.heads.query_heads.clone() * self.heads.head_dim.clone();
        // When the previous layer's MLP convolution finish fuses the residual norm, it does not launch here.
        let normed = if self.chain.conv_residual_norm { residual } else { op::residual_rms_norm("dflash2.input_add_rms_norm", residual, residual, layer.input_norm) };

        // The attention sublayer, a grouped convolution at each end; a projection computes the coefficients from the input.
        let coefficients = op::gemm("dflash2.attn_conv_projection", normed, layer.attn_conv_projection.transposed(), GemmOutput::New);
        let mixed = self.grouped_conv("attn_conv_prepare", normed);
        let qkv = op::gemm("dflash2.qkv_proj", mixed, layer.qkv_proj.transposed(), GemmOutput::New);
        dsl::define_parts(qkv, &[("query", query_width.clone()), ("key", kv_width.clone()), ("value", kv_width.clone())]);
        let attention_dtype = self.chain.attention.dtype();
        let query = if self.chain.qk_norm_rope_kv_write {
            qk_norm_rope_fp8_kv_write("dflash2.qk_norm_rope_kv_write", qkv, layer.q_norm, layer.k_norm, &self.heads, FUSED_WRITE_PAGE_TOKENS)
        } else {
            let query = op::per_head_rms_norm("dflash2.q_norm", dsl::part(qkv, "query"), layer.q_norm);
            let key = op::per_head_rms_norm("dflash2.k_norm", dsl::part(qkv, "key"), layer.k_norm);
            // Each row reads query, key, and cos / sin of the same width.
            let rotated = op::elementwise("dflash2.rope", &[query, key, query, key], vec![query_width.clone() + kv_width.clone()], DTYPE);
            dsl::define_parts(rotated, &[("query", query_width), ("key", kv_width)]);
            // Each block writes its own key / value to the cache too, and attention reads them there.
            self.append_kv("dflash2.query_kv_append", dsl::part(rotated, "key"), dsl::part(qkv, "value"));
            // FA4 reads an fp8 query; that quantization is not priced.
            op::approximate_dtype("dflash2.attention_query", dsl::part(rotated, "query"), attention_dtype, Approximation::PriceOnly("the quantization of the query is not priced; about 0.01 ms, under 0.1% of a decode step (an estimate from bytes)"))
        };
        let attended = self.block_attention(query);
        let output = self.reduce("attn_all_reduce", op::gemm("dflash2.o_proj", attended, layer.o_proj.transposed(), GemmOutput::New));
        let normed = self.conv_finish("attn_conv_finish", output, coefficients, residual, layer.post_attn_norm, Some("post_attn_add_rms_norm"));

        // The MLP sublayer, also with a convolution at each end.
        let coefficients = op::gemm("dflash2.mlp_conv_projection", normed, layer.mlp_conv_projection.transposed(), GemmOutput::New);
        let mixed = self.grouped_conv("mlp_conv_prepare", normed);
        let gate_up = op::gemm("dflash2.gate_up_proj", mixed, layer.gate_up_proj.transposed(), GemmOutput::New);
        let activated = op::silu_and_mul("dflash2.silu_and_mul", gate_up, layer.intermediate.clone());
        let output = self.reduce("ffn_all_reduce", op::gemm("dflash2.down_proj", activated, layer.down_proj.transposed(), GemmOutput::New));
        let next_input_norm = self.layers.get(index + 1).map_or(self.output_norm, |next| next.input_norm);
        self.conv_finish("mlp_conv_finish", output, coefficients, residual, next_input_norm, None)
    }

    fn reduce(&self, name: &str, partial: Tensor) -> Tensor {
        if self.tensor_parallel.rank_count == 1 { partial } else { op::all_reduce(&format!("dflash2.{name}"), partial, self.tensor_parallel) }
    }

    /// The grouped convolution in a block, a byte placeholder: each row reads taps rows, writes one; the narrow coefficients are left out.
    fn grouped_conv(&self, name: &str, input: Tensor) -> Tensor {
        op::elementwise(&format!("dflash2.{name}"), &vec![input; self.conv.taps as usize], vec![self.hidden.clone()], DTYPE)
    }

    /// The convolution finish of a sublayer's output, then added to the residual and normalized with norm_weight. Unfused, the norm is
    /// the separate_norm launch; None means the next layer does it at its start (`input_add_rms_norm`).
    fn conv_finish(&self, name: &str, output: Tensor, coefficients: Tensor, residual: Tensor, norm_weight: Tensor, separate_norm: Option<&str>) -> Tensor {
        if self.chain.conv_residual_norm {
            return op::grouped_conv_residual_rms_norm(&format!("dflash2.{name}_residual_norm"), output, coefficients, residual, norm_weight, self.conv);
        }
        let output = self.grouped_conv(name, output);
        separate_norm.map_or(output, |norm_name| op::residual_rms_norm(&format!("dflash2.{norm_name}"), output, residual, norm_weight))
    }

    /// One launch for the whole batch. If the engine changes backend for many requests, each has a slot and the request count picks one.
    fn block_attention(&self, query: Tensor) -> Tensor {
        let attention = |name: &str| op::sliding_window_block_attention(name, &[query], &self.heads, self.chain.attention.dtype(), DTYPE,
            self.conv.block_len, self.sliding_window, BlockQueryKv::ContextPerRequest);
        let Some((min_requests, large_backends)) = self.chain.attention.large_batch() else { return attention("dflash2.attention") };
        let small = BatchPredicate::row_count_at_most(RowCountSource::Requests, min_requests - 1);
        op::fastest("dflash2.attention_by_batch", vec![
            Candidate::new(|| vec![attention("dflash2.attention")]).only_if(small.clone()),
            Candidate::new(|| vec![attention("dflash2.attention_large_batch")]).only_if(small.negated())
                .with_backends(BackendDefaults::new().kind::<FlashinferAttnRectSpec>(&large_backends)),
        ])[0]
    }

    fn select_candidates(&self, hidden: Tensor) -> Tensor {
        let (top_k, rank) = (self.selector_top_k, self.selector_rank);
        let logits = op::gemm("dflash2.lm_head", hidden, self.lm_head.transposed(), GemmOutput::New);
        let topk = |name: &str| {
            let (values, ids) = op::logits_topk(name, logits, top_k);
            vec![values, ids]
        };
        let candidates = match self.chain.topk.small_rows() {
            None => topk("dflash2.candidate_topk"),
            // The engine uses another kernel when there are few rows.
            Some((max_rows, small_backends)) => {
                let small = BatchPredicate::row_count_at_most(RowCountSource::Tokens, max_rows);
                op::fastest("dflash2.candidate_topk_by_rows", vec![
                    Candidate::new(|| topk("dflash2.candidate_topk")).only_if(small.clone().negated()),
                    Candidate::new(|| topk("dflash2.candidate_topk_small_rows")).only_if(small)
                        .with_backends(BackendDefaults::new().kind::<LogitsTopkSpec>(&small_backends)),
                ])
            }
        };
        // Each rank selects within its vocabulary shard; the scores and the int64 ids are gathered and the scores selected again
        // (vLLM `LogitsProcessor.get_top_k_tokens`).
        let candidate_ids = if self.tensor_parallel.rank_count == 1 { candidates[1] } else {
            let rows = candidates[1].shape()[0].clone();
            let ids = op::approximate_view("dflash2.vocabulary_ids", candidates[1], vec![rows, Extent::Fixed(Dim::lit(2 * top_k))], candidates[1].dtype(),
                Approximation::Undefined("the ids become int64 (two 4-byte columns) and count from the shard's first token; that launch is not priced"));
            let scores = op::all_gather_as_all_reduce("dflash2.candidate_scores_all_gather", candidates[0], self.tensor_parallel);
            let ids = op::all_gather_as_all_reduce("dflash2.candidate_ids_all_gather", ids, self.tensor_parallel);
            let selected = op::logits_topk("dflash2.candidate_topk_merge", scores, top_k).1;
            dsl::omitted_launch("dflash2.select_candidate_ids", &[ids, selected], "reads the ids of the selected candidates");
            selected
        };
        let projected = op::gemm("dflash2.hidden_projection", hidden, self.hidden_projection.transposed(), GemmOutput::New);
        // Each candidate reads two codebook rows, predecessor and successor, each rank wide. As many bytes are written as read.
        let codebook_row = Dim::lit(2 * top_k * rank);
        let row_bytes = codebook_row.clone() * DTYPE.size_bytes();
        let gathered = op::elementwise_with_bytes("dflash2.codebook_gather", &[candidate_ids], projected.shape()[0].row_count_source(), row_bytes.clone(), row_bytes, codebook_row, DTYPE);
        op::pairwise_candidate_scores("dflash2.edge_scores", gathered, projected, top_k, rank)
    }
}

/// The DFlash2 draft attention leaf (`draft_attention`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DraftAttention {
    /// FlashInfer `fa2` ragged rect at bf16 query and KV: the only rect
    /// backend measured on B200 before the FA4 runner; it reads twice the
    /// engine's KV bytes.
    #[default]
    Fa2Bf16,
    /// vLLM's FA4 over the fp8 paged cache with `num_splits = 32`, the FULL
    /// CUDA graph's default (`max_num_splits`): the engine's call. Forward plus
    /// the split combine.
    Fa4Fp8Split32,
    /// `num_splits = 1` (one forward launch) when a launch carries at least
    /// [`NOSPLIT_MIN_REQUESTS`] requests, where it is bit-identical to 32
    /// splits; 32 splits below.
    Fa4Fp8NosplitFrom16,
}

/// Requests per launch from which `fa4_fp8_nosplit_from16` drops the splits.
pub const NOSPLIT_MIN_REQUESTS: u32 = 16;

/// The `draft_attention` choices the launcher schema advertises.
pub const DRAFT_ATTENTIONS: [&str; 3] = ["fa2_bf16", "fa4_fp8_split32", "fa4_fp8_nosplit_from16"];

impl DraftAttention {
    pub fn backends(self) -> Vec<&'static str> {
        vec![match self {
            Self::Fa2Bf16 => "fa2",
            Self::Fa4Fp8Split32 | Self::Fa4Fp8NosplitFrom16 => "vllm_fa4_split32",
        }]
    }

    /// `Some((min_requests, backends))`: launches of at least `min_requests`
    /// requests run these backends instead of [`Self::backends`].
    pub fn large_batch(self) -> Option<(u32, Vec<&'static str>)> {
        match self {
            Self::Fa4Fp8NosplitFrom16 => Some((NOSPLIT_MIN_REQUESTS, vec!["vllm_fa4_nosplit"])),
            _ => None,
        }
    }

    pub fn dtype(self) -> DType {
        match self {
            Self::Fa2Bf16 => DType::Bf16,
            Self::Fa4Fp8Split32 | Self::Fa4Fp8NosplitFrom16 => DType::Fp8E4m3,
        }
    }
}

/// The DFlash2 draft vocabulary top-k (`draft_topk`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DraftTopk {
    /// FlashInfer's deterministic radix top-k (the engine's).
    #[default]
    Flashinfer,
    /// Exact threshold top-k (slice maxima, a per-row threshold, an exact
    /// select over the candidates at or above it) up to
    /// [`THRESHOLD_MAX_ROWS`] rows per launch, where it reproduces FlashInfer's
    /// tie order; FlashInfer above.
    ThresholdSmallRows,
}

/// Rows per launch up to which the threshold top-k reproduces FlashInfer's
/// deterministic tie order (job 22385: ids identical at 512-576 rows, 31% at
/// 640 and 768, where FlashInfer takes another path).
pub const THRESHOLD_MAX_ROWS: u32 = 560;

/// The `draft_topk` choices the launcher schema advertises.
pub const DRAFT_TOPKS: [&str; 2] = ["flashinfer", "threshold_small_rows"];

impl DraftTopk {
    /// `small_rows` of the selector config: launches of at most `max_rows`
    /// rows run these backends instead of FlashInfer's.
    pub fn small_rows(self) -> Option<(u32, Vec<&'static str>)> {
        match self {
            Self::Flashinfer => None,
            Self::ThresholdSmallRows => Some((THRESHOLD_MAX_ROWS, vec!["triton_threshold"])),
        }
    }
}

/// The DFlash2 draft-chain options (all off by default).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Dflash2DraftChain {
    pub attention: DraftAttention,
    pub topk: DraftTopk,
    /// `draft_context_kv_store`: one launch normalizes, rotates and writes
    /// every draft layer's context K/V.
    pub context_kv_store: bool,
    /// `draft_qk_norm_rope_kv_write`: one launch for q/k norm, RoPE, the fp8
    /// query quant and the block's K/V write.
    pub qk_norm_rope_kv_write: bool,
    /// `draft_conv_residual_norm`: each conv finish fused with the residual
    /// RMSNorm after it.
    pub conv_residual_norm: bool,
}

impl Dflash2DraftChain {
    /// Fail on a combination no engine runs.
    pub fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.qk_norm_rope_kv_write || self.attention != DraftAttention::Fa2Bf16,
            "draft_qk_norm_rope_kv_write emits an fp8 query and fp8 K/V for the FA4 call; \
             it needs an fa4_fp8_* draft_attention, not fa2_bf16"
        );
        Ok(())
    }
}
