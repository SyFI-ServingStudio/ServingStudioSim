//! MSA2 attention sublayer (tech report §2.1, §4.2): K and V share one cached 256-dim vector, and the indexer selects 128 blocks of 16
//! tokens per row. The four placements ([`AttentionPlacement`]) use the same ops and differ in which rows and heads each rank has and in
//! the communication between them.
//!
//! The sublayer starts from the previous sublayer's output: in_norm adds it to the residual stream and normalizes. A dense layer's
//! post_norm (the same for the attention output) also runs in this sublayer's rank region: each group goes on to it without waiting for
//! the others. An MoE layer's post_norm is part of the MoE launch (see `ffn`).

use crate::unison::model::minimax_m4::config::{AttentionPlacement, AttentionPrologue};
use crate::timing::bridge::DType;
use crate::timing::kernels::{FixedCollectiveOp, FusedBlockIndexerDecodeSpec};
use crate::timing::{BackendDefaults, Dim};
use crate::unison::batch::{BatchPredicate, RowCountSource};
use crate::unison::dsl::{self, Approximation, Extent, Tensor};
use crate::unison::op::block_sparse_attention::{self as sparse, BlockIndexer, SharedKvGeometry};
use crate::unison::op::{self, Candidate, CommunicationGroup, GemmOutput, MessageRows, NormCastOutputs, RowsPerRank};

use super::batch::{
    has_rows, ATTENDED_CONTEXTS, EVEN_GROUP_ROWS, EXPERT_RANKS, INDEXER_SLICE, INDEXER_SLICE_ROWS, INDEX_KEYS, LOCAL_CONTEXTS, MERGED_CANDIDATES, OWN_CACHE_ROWS,
    SHARD_ROWS,
};
use super::model::{Deployment, GroupStream};

/// L1 has no price for the quantization in front of a projection.
pub const QUANTIZATION_NOT_PRICED: Approximation =
    Approximation::PriceOnly("the quantization is taken as fused into the kernel that writes these rows, whose measured price does not include it");
const SCALES_NOT_EXCHANGED: Approximation =
    Approximation::PriceOnly("the attention launch already wrote MXFP8; the exchange is priced on the data bytes without the scales");

/// One MSA2 attention layer.
pub struct Msa2AttentionBlock {
    deployment: Deployment,
    cache: SharedKvGeometry,
    indexer: BlockIndexer,
    in_norm: Tensor,
    /// Only in dense layers.
    post_norm: Option<Tensor>,
    projections: Projections,
    /// [hidden, heads·value_dim].
    output_projection: Tensor,
    /// The K/V slots per request on the GPU, when the cache is in host memory.
    device_buffer: Option<Tensor>,
}

/// How the input-side projections are split.
enum Projections {
    /// One GEMM produces everything: q | shared_kv | index_query | index_key.
    Packed(Tensor),
    /// q is split by head over the projection group; the rest is small, and each rank computes it on its own rows only.
    Split { query: Tensor, cache_and_index: Tensor },
}

/// Projection outputs: the FP8 cache vector and the indexer's query and key all come from the bf16 projection output.
struct IndexInputs {
    shared_kv: Tensor,
    index_query: Tensor,
    index_key: Tensor,
}

impl Msa2AttentionBlock {
    pub fn new(layer: usize, deployment: &Deployment, with_post_norm: bool) -> Self {
        let model = &deployment.model;
        let name = |local: &str| format!("layers.{layer}.attention.{local}");
        let hidden = deployment.hidden.clone();
        let heads = deployment.heads_per_rank.clone();
        let head_dim = Dim::param("head_dim", model.head_dim);
        let value_dim = Dim::param("value_dim", model.v_head_dim);
        let query_width = heads.clone() * head_dim.clone();
        let index_query_width = Dim::param("index_heads", model.index_n_heads) * model.index_head_dim;
        let index_key_width = Dim::param("index_head_dim", model.index_head_dim);
        let cache_and_index_width = head_dim.clone() + index_query_width + index_key_width;
        let weight = |local: &str, width: Dim| dsl::parameter(&name(local), vec![width, hidden.clone()], DType::Mxfp8E4m3);
        let split = match deployment.parallel.attention {
            AttentionPlacement::HeadParallel => false,
            // A projection group of one rank has no heads to split.
            AttentionPlacement::ContextParallel => deployment.tensor_parallel_size > 1,
            AttentionPlacement::RequestOwned | AttentionPlacement::DecodeContextParallel { .. } => true,
        };
        Msa2AttentionBlock {
            cache: SharedKvGeometry { head_dim, rope_dim: model.qk_rope_head_dim, value_dim: value_dim.clone(), page_tokens: model.sparse_block_size },
            indexer: BlockIndexer {
                heads: model.index_n_heads,
                head_dim: model.index_head_dim,
                rope_dim: model.index_rope_head_dim,
                pool_tokens: model.index_compress_ratio,
                block_tokens: model.sparse_block_size,
                page_tokens: OFFICIAL_INDEX_PAGE_TOKENS,
                selected_blocks: model.sparse_topk_blocks,
                key_dtype: DType::Nvfp4E2m1,
                max_context: deployment.parallel.max_model_len,
            },
            in_norm: dsl::parameter(&name("in_norm.weight"), vec![hidden.clone()], DType::Bf16),
            post_norm: with_post_norm.then(|| dsl::parameter(&name("post_norm.weight"), vec![hidden.clone()], DType::Bf16)),
            projections: if split {
                Projections::Split { query: weight("q_proj.weight", query_width), cache_and_index: weight("kv_index_proj.weight", cache_and_index_width) }
            } else {
                Projections::Packed(weight("qkv_index_proj.weight", query_width + cache_and_index_width))
            },
            device_buffer: deployment.host_kv.as_ref().map(|host_kv| host_kv.device_buffer(layer, &Dim::param("head_dim", model.head_dim))),
            output_projection: dsl::parameter(&name("o_proj.weight"), vec![hidden, heads * value_dim], DType::Mxfp8E4m3),
            deployment: deployment.clone(),
        }
    }

    /// Takes each projection group's stream, returns its attention output [SHARD_ROWS, hidden], normalized if there is a post_norm.
    pub fn forward(&self, streams: &[GroupStream]) -> Vec<Tensor> {
        match self.deployment.parallel.attention {
            AttentionPlacement::HeadParallel => self.per_group(streams, |stream| self.head_parallel(stream)),
            AttentionPlacement::RequestOwned => self.per_group(streams, |stream| self.request_owned(stream)),
            AttentionPlacement::DecodeContextParallel { exchange } => self.per_group(streams, |stream| self.decode_context_parallel(stream, exchange)),
            AttentionPlacement::ContextParallel => self.context_parallel(streams),
        }
    }

    fn per_group(&self, streams: &[GroupStream], region: impl Fn(GroupStream) -> Tensor) -> Vec<Tensor> {
        dsl::per_rank_with_local_batch(streams.len() as u32, |group| dsl::when(&has_rows(RowCountSource::PaddedTokens), || {
            let stream = streams[group as usize];
            self.normalize_output(stream, region(stream))
        }))
    }

    fn normalize_output(&self, stream: GroupStream, attended: Tensor) -> Tensor {
        match self.post_norm {
            Some(weight) => op::residual_rms_norm("post_norm", attended, stream.residual, weight),
            None => attended,
        }
    }

    // ───── Shared steps ─────

    fn rows_per_request(&self) -> u32 {
        self.deployment.rows_per_request
    }

    fn rows_per_rank(&self) -> RowsPerRank {
        self.deployment.rows_per_rank()
    }

    fn input_norm(&self, stream: GroupStream) -> Tensor {
        op::residual_rms_norm("in_norm", stream.sublayer_output, stream.residual, self.in_norm)
    }

    /// Gathers the rows of the group's ranks and quantizes them into the projection's MXFP8 input.
    fn gather_rows(&self, normed: Tensor) -> Tensor {
        let gathered = op::row_all_gather("ag", &[normed], self.rows_per_rank(), RowCountSource::PaddedTokens, &self.deployment.row_group);
        op::approximate_dtype("ag_mxfp8", gathered, DType::Mxfp8E4m3, QUANTIZATION_NOT_PRICED)
    }

    /// The three parts of the projection output that the cache and the indexer use.
    fn define_projection_parts(&self, projected: Tensor, query_width: Option<Dim>) -> IndexInputs {
        let index_key_width = Dim::lit(self.indexer.head_dim);
        let mut parts: Vec<(&str, Dim)> = query_width.into_iter().map(|width| ("query", width)).collect();
        parts.extend([
            ("shared_kv", self.cache.head_dim.clone()),
            ("index_query", index_key_width.clone() * self.indexer.heads),
            ("index_key", index_key_width),
        ]);
        dsl::define_parts(projected, &parts);
        IndexInputs { shared_kv: dsl::part(projected, "shared_kv"), index_query: dsl::part(projected, "index_query"), index_key: dsl::part(projected, "index_key") }
    }

    /// RoPE, then writes the KV cache and the index cache. Returns the FP8 query.
    fn write_caches(&self, query: Tensor, inputs: &IndexInputs) -> Tensor {
        match self.deployment.parallel.attention_prologue {
            AttentionPrologue::Fused => sparse::shared_kv_norm_rope_write_with_index("prologue", query, inputs.shared_kv, inputs.index_key, &self.cache, &self.indexer),
            AttentionPrologue::Separate => {
                let query = sparse::shared_kv_norm_rope_write("prologue", query, inputs.shared_kv, &self.cache);
                self.write_index_keys(inputs.index_key);
                query
            }
        }
    }

    fn write_index_keys(&self, index_key: Tensor) {
        let max_rows = self.deployment.row_group.max_total_tokens;
        // The unfilled window, plus the rows speculative verification may roll back.
        let state_tokens = self.indexer.pool_tokens + self.rows_per_request() - 1;
        sparse::index_key_compress_prefill("index_key_compress", index_key, state_tokens, max_rows, &self.indexer);
        // One launch pools, one writes the state back.
        sparse::index_key_compress_decode("index_key_compress_decode", index_key, self.rows_per_request(), 2, &self.indexer);
        sparse::index_key_store("index_key_store", index_key, self.rows_per_request(), max_rows, &self.indexer);
    }

    /// Selects blocks for the batch's rows. Decode has two implementations; the faster one in the iteration is taken.
    fn select_blocks(&self, index_query: Tensor) -> Tensor {
        let prefill_blocks = sparse::block_indexer_prefill("indexer_prefill", index_query, &self.indexer);
        self.select_decode_blocks(index_query);
        prefill_blocks
    }

    fn select_decode_blocks(&self, index_query: Tensor) -> Tensor {
        let rows_per_request = self.rows_per_request();
        // Profile grid of the official indexer: above 8 rows per request, only up to 512 requests are measured.
        let official_max_requests = if rows_per_request > 8 { 512 } else { 2048 };
        let candidate = |name: &'static str, backend: &'static str, max_requests: u32| {
            Candidate::new(move || vec![sparse::block_indexer_decode(name, index_query, rows_per_request, max_requests, &self.indexer)])
                .with_backends(BackendDefaults::new().kind::<FusedBlockIndexerDecodeSpec>(&[backend]))
        };
        op::fastest("indexer_decode", vec![candidate("official", OFFICIAL_INDEXER_BACKEND, official_max_requests), candidate("persistent", "persistent_tiles", 2048)])[0]
    }

    /// Attention of decode and of prefill rows into one output. Returns o_proj's MXFP8 input (the epilogue writes quantized rows).
    fn attend(&self, query: Tensor, blocks: Tensor) -> Tensor {
        let output = sparse::block_sparse_attention_decode("attn_decode", query, blocks, self.rows_per_request(), &self.cache, &self.indexer);
        sparse::block_sparse_attention_prefill("attn_prefill", query, blocks, output, &self.cache, &self.indexer);
        output
    }

    /// The selected blocks this rank's buffers miss come from host memory, when the cache is there.
    fn copy_missing_blocks(&self, blocks: Tensor) {
        if let (Some(host_kv), Some(device_buffer)) = (&self.deployment.host_kv, self.device_buffer) {
            host_kv.copy_missing_blocks(blocks, device_buffer);
        }
    }

    // ───── Heads split over the group's ranks ─────

    /// A DP group's heads are split over tp ranks; every rank has a whole copy of the KV and the index cache.
    fn head_parallel(&self, stream: GroupStream) -> Tensor {
        let Projections::Packed(projection) = self.projections else { panic!("the head-parallel projection is one GEMM") };
        let projected = self.project_rows(stream, projection);
        let inputs = self.define_projection_parts(projected, Some(self.deployment.heads_per_rank.clone() * self.cache.head_dim.clone()));
        let query = self.write_caches(dsl::part(projected, "query"), &inputs);
        let blocks = match self.deployment.parallel.indexer_split {
            IndexerSplit::Rows if self.deployment.tensor_parallel_size > 1 => {
                let selected = dsl::on_batch(INDEXER_SLICE, || self.select_blocks(inputs.index_query));
                let selected = dsl::view_with_rows(selected, INDEXER_SLICE_ROWS, "selected_slice");
                let gathered = op::fixed_collective("indexer_select_ag", FixedCollectiveOp::AllGather, &[selected], MessageRows::ThisBatch, self.group(), vec![])[0];
                dsl::view_with_rows(gathered, RowCountSource::PaddedTokens, "selected_blocks")
            }
            _ => self.select_blocks(inputs.index_query),
        };
        self.copy_missing_blocks(blocks);
        self.project_output(self.attend(query, blocks))
    }

    /// Normalizes, gathers the group's rows, projects.
    fn project_rows(&self, stream: GroupStream, projection: Tensor) -> Tensor {
        let deployment = &self.deployment;
        if deployment.tensor_parallel_size == 1 {
            // A single rank feeds its own rows to its own MXFP8 projection, so the norm's launch also writes the MXFP8.
            let outputs = NormCastOutputs { bf16: false, nvfp4: false, extra_scale_layout: None, max_rows: deployment.row_group.max_total_tokens };
            let normed = op::residual_rms_norm_cast("in_norm", stream.sublayer_output, stream.residual, self.in_norm, &outputs).mxfp8;
            let rows = dsl::view_with_rows(normed, RowCountSource::PaddedTokens, "attention_rows");
            return op::gemm("qkv_index_proj", rows, projection.transposed(), GemmOutput::New);
        }
        let normed = self.input_norm(stream);
        op::fastest("in_projection", vec![
            Candidate::new(|| vec![op::gemm("qkv_index_proj", self.gather_rows(normed), projection.transposed(), GemmOutput::New)]),
            Candidate::new(|| vec![op::fused_all_gather_gemm("fused_ag", normed, projection, EVEN_GROUP_ROWS, RowCountSource::PaddedTokens, &deployment.row_group)])
                .only_if(at_least(EVEN_GROUP_ROWS, deployment.parallel.fused_ag_min_rows)),
        ])[0]
    }

    /// Output projection; the partial sums are reduced and split by row back to the ranks.
    fn project_output(&self, attended: Tensor) -> Tensor {
        let deployment = &self.deployment;
        let rows = op::quantized_by_producer("attention_mxfp8", attended, DType::Mxfp8E4m3);
        if deployment.tensor_parallel_size == 1 {
            let output = op::gemm("o_proj", rows, self.output_projection.transposed(), GemmOutput::New);
            return dsl::view_with_rows(output, SHARD_ROWS, "attention_output");
        }
        op::fastest("out_projection", vec![
            Candidate::new(|| vec![self.project_output_and_scatter(rows)]),
            Candidate::new(|| vec![op::fused_gemm_reduce_scatter("fused_rs", rows, self.output_projection, EVEN_GROUP_ROWS, SHARD_ROWS, &deployment.row_group)])
                .only_if(at_least(EVEN_GROUP_ROWS, deployment.parallel.fused_rs_min_rows)),
        ])[0]
    }

    fn project_output_and_scatter(&self, rows: Tensor) -> Tensor {
        let partial = op::gemm("o_proj", rows, self.output_projection.transposed(), GemmOutput::New);
        op::row_reduce_scatter("rs", partial, self.rows_per_rank(), SHARD_ROWS, &self.deployment.row_group)
    }

    // ───── Each request owned by one rank ─────

    /// Each rank has its own requests (report §3.3.1): their KV, index cache, indexer and all-head attention are on that rank; only the q
    /// and o projections are split over the group.
    fn request_owned(&self, stream: GroupStream) -> Tensor {
        let Projections::Split { query: query_projection, cache_and_index } = self.projections else { panic!("owner attention has split projections") };
        let deployment = &self.deployment;
        let rows = self.gather_rows(self.input_norm(stream));
        let query = op::gemm("q_proj", rows, query_projection.transposed(), GemmOutput::New);
        let query = op::approximate_dtype("q_fp8", query, DType::Fp8E4m3, QUANTIZATION_NOT_PRICED);
        let own_heads = op::row_reduce_scatter("q_to_owner", query, self.rows_per_rank(), SHARD_ROWS, &deployment.row_group)
            .approximated(Approximation::Undefined("the engine runs an all-to-all: each rank sends every owner the owner's rows of the heads it projected; recorded as a reduce-scatter, whose sum is extra work"));
        let attended = dsl::per_rank_with_local_batch(deployment.tensor_parallel_size, |_owner| {
            dsl::when(&has_rows(RowCountSource::PaddedTokens), || {
                let own_rows = dsl::view_with_rows(rows, RowCountSource::PaddedTokens, "own_rows");
                let projected = op::gemm("kv_index_proj", own_rows, cache_and_index.transposed(), GemmOutput::New);
                let inputs = self.define_projection_parts(projected, None);
                let query = self.write_caches(self.all_heads(own_heads), &inputs);
                let blocks = self.select_blocks(inputs.index_query);
                self.copy_missing_blocks(blocks);
                self.attend(query, blocks)
            })
        });
        // Each owner sends every rank that rank's heads for the owner's rows: the same traffic as an all-gather.
        let shard = dsl::view_with_rows(dsl::own_rank("owner", attended), SHARD_ROWS, "attended_rows");
        let one_ranks_heads = self.one_ranks_heads(shard);
        let rows = op::row_all_gather("o_to_heads", &[one_ranks_heads], self.rows_per_rank(), RowCountSource::PaddedTokens, &deployment.row_group);
        self.project_output_and_scatter(op::approximate_dtype("attention_mxfp8", rows, DType::Mxfp8E4m3, SCALES_NOT_EXCHANGED))
    }

    /// All heads for this rank's own rows, joined from the q every rank sent (bf16, the projection's layout, into the prologue).
    fn all_heads(&self, received: Tensor) -> Tensor {
        let width = Dim::param("heads", self.deployment.model.num_attention_heads) * self.cache.head_dim.clone();
        op::approximate_view("all_heads", received, vec![Extent::BatchRows(RowCountSource::PaddedTokens), Extent::Fixed(width)], DType::Bf16,
            Approximation::Undefined("stands for the heads received from every rank side by side; the exchange before records one rank's heads"))
    }

    /// The heads sent to one rank, out of the attention output of all heads.
    fn one_ranks_heads(&self, attended: Tensor) -> Tensor {
        let width = self.deployment.heads_per_rank.clone() * self.cache.value_dim.clone();
        let other_ranks = attended.last_dim() - width.clone();
        dsl::define_parts(attended, &[("one_ranks_heads", width), ("other_ranks_heads", other_ranks)]);
        dsl::part(attended, "one_ranks_heads")
    }

    // ───── Decode: each request's cache split by block over the group's ranks ─────

    /// Each rank stores 1/tp of each request's blocks. It scores its own blocks and picks candidates; after these are merged into the
    /// global top-k it attends only to its own blocks among them. The partial outputs (numerator and log-sum-exp) then go back by head
    /// and are combined.
    fn decode_context_parallel(&self, stream: GroupStream, exchange: DcpExchange) -> Tensor {
        let Projections::Split { query: query_projection, cache_and_index } = self.projections else { panic!("DCP has split projections") };
        let deployment = &self.deployment;
        let ranks = deployment.tensor_parallel_size;
        let heads = deployment.heads_per_rank.clone();
        let normed = self.input_norm(stream);
        let query = op::gemm("q_proj", self.gather_rows(normed), query_projection.transposed(), GemmOutput::New);
        let own_rows = op::approximate_dtype("own_rows_mxfp8", normed, DType::Mxfp8E4m3, QUANTIZATION_NOT_PRICED);
        let projected = op::gemm("kv_index_proj", own_rows, cache_and_index.transposed(), GemmOutput::New);
        let inputs = self.define_projection_parts(projected, None);
        // RoPE and the cache write run on this rank's own rows only (all heads).
        let own_query = self.with_width(query, "own_query", OWN_CACHE_ROWS, self.deployment.model.num_attention_heads * self.cache.head_dim.get(), DType::Bf16,
            Approximation::PriceOnly("the prologue takes this rank's query heads on all rows; it is priced as all heads on this rank's own rows"));
        let own_query = sparse::shared_kv_norm_rope_write("prologue", own_query, dsl::view_with_rows(inputs.shared_kv, OWN_CACHE_ROWS, "own_shared_kv"), &self.cache);
        let key_bytes = index_key_bytes(self.indexer.head_dim);
        let cache_row_bytes = self.indexer.heads * key_bytes + self.cache.head_dim.get() + key_bytes;
        let new_keys = self.with_width(projected, "new_kv_and_index", SHARD_ROWS, cache_row_bytes, DType::Fp8E4m3,
            Approximation::Undefined("stands for the NVFP4 index queries, the FP8 K/V row and the NVFP4 index key of this rank's rows; the buffer that holds them is not recorded"));
        self.exchange("kv_index_all_gather", new_keys, FixedCollectiveOp::AllGather, exchange);
        let query_rows = self.with_width(own_query, "query_rows", RowCountSource::PaddedTokens, (heads.clone() * self.cache.head_dim.clone()).get(), DType::Fp8E4m3,
            Approximation::PriceOnly("this rank's query heads on all rows, which the prologue is priced on as all heads on its own rows"));
        let gathered_query = self.exchange("q_all_gather", query_rows, FixedCollectiveOp::AllGather, exchange);
        let all_heads = self.with_width(gathered_query, "all_heads", RowCountSource::PaddedTokens, self.deployment.model.num_attention_heads * self.cache.head_dim.get(), DType::Fp8E4m3,
            Approximation::PriceOnly("the exchange before records what one rank sends; this is what it receives from all of them"));
        let local_blocks = dsl::on_batch(LOCAL_CONTEXTS, || {
            self.write_index_keys(inputs.index_key);
            sparse::block_indexer_prefill("indexer_prefill", inputs.index_query, &self.indexer);
            self.select_decode_blocks(inputs.index_query)
        });
        // One candidate: a 4-byte score and a 4-byte block number.
        let candidates = self.with_width(local_blocks, "candidates", RowCountSource::PaddedTokens, self.indexer.selected_blocks * 2, DType::Fp32,
            Approximation::PriceOnly("the indexer writes the score next to each block id; its recorded output has only the ids"));
        let candidates = self.exchange("candidate_all_gather", candidates, FixedCollectiveOp::AllGather, exchange);
        let max_candidates = self.indexer.max_context.div_ceil(self.indexer.block_tokens);
        let blocks = sparse::merge_topk("candidate_merge", candidates, MERGED_CANDIDATES, max_candidates, &self.indexer);
        let attended = dsl::on_batch(ATTENDED_CONTEXTS, || self.attend(all_heads, blocks));
        // Partial output per head: a bf16 numerator and one fp32 log-sum-exp.
        let partial_bytes = (heads.clone() * (self.cache.value_dim.clone() * 2_u32 + DType::Fp32.size_bytes())).get();
        let partial = self.with_width(attended, "partial_output", RowCountSource::PaddedTokens, partial_bytes, DType::Fp8E4m3,
            Approximation::Undefined("stands for one rank's heads of the partial output, bf16, and their fp32 log-sum-exp; the attention records only its FP8 output"));
        let received = self.exchange("partial_all_to_all", partial, FixedCollectiveOp::AllToAll, exchange);
        let received = self.with_width(received, "partials_of_all_ranks", RowCountSource::PaddedTokens, ranks * partial_bytes, DType::Fp8E4m3,
            Approximation::PriceOnly("the exchange before records what one rank sends; this is what it receives from all of them"));
        // L1 has no config this wide for the combine kernel: it is priced in units the size of one index-key state read or write.
        let state_bytes = 2 * self.indexer.head_dim * DType::Fp32.size_bytes();
        let combined = op::elementwise_in_units("combine", &[received], vec![heads * self.cache.value_dim.clone()], DType::Mxfp8E4m3, (state_bytes, state_bytes));
        self.project_output_and_scatter(combined)
    }

    /// One exchange across ranks.
    fn exchange(&self, name: &str, sent: Tensor, operation: FixedCollectiveOp, exchange: DcpExchange) -> Tensor {
        // A layer's four exchanges share the measured cross-rank wait equally.
        const EXCHANGES: f32 = 4.0;
        let nccl = || op::fixed_collective(name, operation, &[sent], MessageRows::ThisBatch, self.group(), vec![])[0];
        match exchange {
            DcpExchange::Fused { sync_ns } => op::in_kernel_exchange(name, sent, self.deployment.hidden.clone(), sync_ns as f32 * 1e-6 / EXCHANGES, &self.deployment.row_group),
            DcpExchange::Nccl => nccl(),
            // Ablation: the exchange takes no time, but its message size is still logged.
            DcpExchange::Off => dsl::when(&has_rows(RowCountSource::PaddedTokens).negated(), nccl),
        }
    }

    fn with_width(&self, input: Tensor, name: &str, rows: RowCountSource, width: u32, dtype: DType, approximation: Approximation) -> Tensor {
        op::approximate_view(name, input, vec![Extent::BatchRows(rows), Extent::Fixed(Dim::lit(width))], dtype, approximation)
    }

    // ───── Prefill: one request's rows split over all ranks ─────

    /// Each chunk's rows are split into contiguous ranges over all ranks, and every rank stores the whole KV: after writing its own
    /// range, all ranks all-gather the new KV and keys, then each attends to the whole context. The projections are still split over each
    /// projection group.
    fn context_parallel(&self, streams: &[GroupStream]) -> Vec<Tensor> {
        let deployment = &self.deployment;
        let groups = streams.len() as u32;
        let has_group_rows = has_rows(RowCountSource::PaddedTokens);
        let prepared = dsl::per_rank_with_local_batch(groups, |group| {
            dsl::when(&has_group_rows, || {
                let normed = self.input_norm(streams[group as usize]);
                let (rows, received_query, packed) = match self.projections {
                    Projections::Packed(projection) => {
                        let rows = dsl::view_with_rows(op::approximate_dtype("rows_mxfp8", normed, DType::Mxfp8E4m3, QUANTIZATION_NOT_PRICED), RowCountSource::PaddedTokens, "group_rows");
                        let projected = op::gemm("qkv_index_proj", rows, projection.transposed(), GemmOutput::New);
                        (rows, None, Some(projected))
                    }
                    Projections::Split { query, .. } => {
                        let rows = self.gather_rows(normed);
                        let query = op::gemm("q_proj", rows, query.transposed(), GemmOutput::New);
                        // Each rank returns its heads' FP8 q for the other ranks' rows; NCCL pads every block to the busiest rank.
                        let query = dsl::view_with_rows(op::approximate_dtype("q_fp8", query, DType::Fp8E4m3, QUANTIZATION_NOT_PRICED), SHARD_ROWS, "query_block");
                        (rows, Some(op::fixed_collective("q_to_rows", FixedCollectiveOp::AllToAll, &[query], MessageRows::ThisBatch, self.group(), vec![])[0]), None)
                    }
                };
                dsl::per_rank_with_local_batch(deployment.tensor_parallel_size, |_rank| {
                    dsl::when(&has_group_rows, || {
                        let (query, inputs) = match (&self.projections, packed) {
                            (Projections::Split { cache_and_index, .. }, _) => {
                                let own_rows = dsl::view_with_rows(rows, RowCountSource::PaddedTokens, "own_rows");
                                let projected = op::gemm("kv_index_proj", own_rows, cache_and_index.transposed(), GemmOutput::New);
                                (self.all_heads(received_query.expect("q was received when the projection group has several ranks")), self.define_projection_parts(projected, None))
                            }
                            (Projections::Packed(_), projected) => {
                                let projected = projected.expect("a one-rank projection group projects everything at once");
                                let inputs = self.define_projection_parts(projected, Some(deployment.heads_per_rank.clone() * self.cache.head_dim.clone()));
                                (dsl::part(projected, "query"), inputs)
                            }
                        };
                        let query = self.write_caches(query, &inputs);
                        (query, inputs.index_query, inputs.shared_kv)
                    })
                })
            })
        });
        self.gather_new_cache(dsl::own_rank("new_cache_rank", prepared.iter().flatten().map(|(_, _, new_cache)| *new_cache).collect()));
        dsl::per_rank_with_local_batch(groups, |group| {
            dsl::when(&has_group_rows, || {
                let attended = dsl::per_rank_with_local_batch(deployment.tensor_parallel_size, |rank| {
                    let (query, index_query, _) = prepared[group as usize][rank as usize];
                    let blocks = sparse::block_indexer_prefill("indexer_prefill", index_query, &self.indexer);
                    let output_shape = vec![Extent::BatchRows(RowCountSource::PaddedTokens),
                        Extent::Fixed(Dim::param("heads", deployment.model.num_attention_heads) * self.cache.value_dim.clone())];
                    let output = dsl::uninitialized_activation("attention_rows", output_shape, DType::Fp8E4m3, false);
                    sparse::block_sparse_attention_prefill("attn_prefill", query, blocks, output, &self.cache, &self.indexer);
                    output
                });
                let stream = streams[group as usize];
                if deployment.tensor_parallel_size == 1 {
                    let rows = op::quantized_by_producer("attention_mxfp8", attended[0], DType::Mxfp8E4m3);
                    let output = op::gemm("o_proj", rows, self.output_projection.transposed(), GemmOutput::New);
                    return self.normalize_output(stream, dsl::view_with_rows(output, SHARD_ROWS, "attention_output"));
                }
                let block = dsl::view_with_rows(self.one_ranks_heads(dsl::own_rank("block_rank", attended)), SHARD_ROWS, "output_block");
                let received = op::fixed_collective("o_to_heads", FixedCollectiveOp::AllToAll, &[block], MessageRows::ThisBatch, self.group(), vec![])[0];
                let rows = dsl::view_with_rows(op::approximate_dtype("attention_mxfp8", received, DType::Mxfp8E4m3, SCALES_NOT_EXCHANGED), RowCountSource::PaddedTokens, "gathered_heads");
                self.normalize_output(stream, self.project_output_and_scatter(rows))
            })
        })
    }

    /// Gathers all new KV and index keys on every rank: an equal-size collective at the size of the rank with the most bytes.
    fn gather_new_cache(&self, shared_kv: Tensor) {
        // From 2^6 rows per rank on, power-of-two row counts are measured directly (the standard grid interpolates poorly here).
        const MIN_EXACT_ROWS_LOG2: u32 = 6;
        const JUST_WRITTEN: Approximation = Approximation::Undefined("stands for the cache rows this rank just wrote; the prologue does not record them");
        let deployment = &self.deployment;
        let key_bytes = index_key_bytes(self.indexer.head_dim);
        let bytes = |rows: u32| u64::from(rows) * u64::from(self.cache.head_dim.get()) + u64::from(rows / self.indexer.pool_tokens) * u64::from(key_bytes);
        let rank_budget = deployment.row_group.max_total_tokens.div_ceil(deployment.tensor_parallel_size);
        let exact_messages = (MIN_EXACT_ROWS_LOG2..u32::BITS).map(|power| 1_u32 << power).take_while(|&rows| rows <= rank_budget).map(bytes).collect();
        dsl::on_batch(EXPERT_RANKS, || {
            let new_kv = self.with_width(shared_kv, "new_kv", RowCountSource::PaddedTokens, self.cache.head_dim.get(), DType::Fp8E4m3, JUST_WRITTEN);
            let new_keys = self.with_width(shared_kv, "new_index_keys", INDEX_KEYS, key_bytes, DType::Fp8E4m3, JUST_WRITTEN);
            let all_ranks = CommunicationGroup { rank_count: deployment.expert_parallel_size, fabric: deployment.row_group.fabric };
            op::fixed_collective("new_kv_all_gather", FixedCollectiveOp::AllGather, &[new_kv, new_keys], MessageRows::BusiestRank, all_ranks, exact_messages);
        });
    }

    fn group(&self) -> CommunicationGroup {
        self.deployment.group()
    }
}

/// The row count has reached minimum.
pub fn at_least(rows: RowCountSource, minimum: u32) -> BatchPredicate {
    match minimum.checked_sub(1) {
        Some(below) => BatchPredicate::row_count_at_most(rows, below).negated(),
        // A threshold of 0 always holds.
        None => BatchPredicate::row_count_at_most(rows, u32::MAX),
    }
}

/// Tokens per index-cache page of the official MSA v2 indexer (its `PAGE_SIZE`).
pub const OFFICIAL_INDEX_PAGE_TOKENS: u32 = 128;

/// The official MSA v2 Q4KV4 indexer backend of both fused selection kinds.
pub const OFFICIAL_INDEXER_BACKEND: &str = "msa2_official_q4kv4";

/// How the block indexer's work is placed on the TP ranks (module docs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IndexerSplit {
    /// Every rank runs the whole indexer on every row.
    #[default]
    Replicated,
    /// Each rank scores a 1/tp slice of the query rows; block ids all-gathered.
    Rows,
}

impl IndexerSplit {
    pub fn parse(s: &str) -> anyhow::Result<Self> {
        match s {
            "replicated" => Ok(Self::Replicated),
            "rows" => Ok(Self::Rows),
            other => anyhow::bail!("indexer_split must be replicated or rows, got {other:?}"),
        }
    }
}

/// Bytes of one compressed index key (centroid row) in the cache: NVFP4, E2M1
/// codes plus one E4M3 scale per 16 values (MSA nv_dev E2E_DEFINITIONS.md
/// section 1.1 "Index-K compression"; `idx_cache` [blocks, 4, 64] +
/// `idx_cache_scales` [blocks, 4, 8]).
pub fn index_key_bytes(index_head_dim: u32) -> u32 {
    index_head_dim / 2 + index_head_dim.div_ceil(16)
}

/// How the DCP exchanges are priced.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DcpExchange {
    /// In-kernel NVLink peer writes: bytes at the one-shot NVLink all-gather
    /// rate plus `sync_ns` of cross-rank waits per layer.
    Fused { sync_ns: u32 },
    /// Four standalone NCCL collectives.
    Nccl,
    /// Free exchanges (upper bound).
    Off,
}

impl DcpExchange {
    /// `dcp_exchange` (`fused` | `nccl` | `none`) with its
    /// `dcp_exchange_sync_us`: positive for `fused`, 0 otherwise.
    pub fn parse(mode: &str, sync_us: f64) -> anyhow::Result<Self> {
        Ok(match mode {
            "fused" => {
                anyhow::ensure!(
                    sync_us.is_finite() && sync_us > 0.0,
                    "fused DCP exchanges need dcp_exchange_sync_us > 0 (the measured per-layer \
                     cross-rank wait), got {sync_us}"
                );
                Self::Fused {
                    sync_ns: (sync_us * 1e3).round() as u32,
                }
            }
            "nccl" | "none" => {
                anyhow::ensure!(
                    sync_us == 0.0,
                    "dcp_exchange_sync_us applies to fused exchanges only"
                );
                if mode == "nccl" {
                    Self::Nccl
                } else {
                    Self::Off
                }
            }
            other => anyhow::bail!("dcp_exchange must be fused, nccl or none, got {other:?}"),
        })
    }
}
