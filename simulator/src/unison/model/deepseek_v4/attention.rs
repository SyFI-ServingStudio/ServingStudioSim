//! One layer's attention: MLA over a sliding window plus compressed KV: none at ratio 1, all entries at 128, the indexer's top-k at 4.

use crate::unison::model::deepseek_v4::config::DeepseekV4ModelCfg;
use crate::timing::bridge::DType;
use crate::timing::Dim;
use crate::unison::batch::RowCountSource;
use crate::unison::dsl::{self, Approximation, AsyncStream, Extent, Tensor};
use crate::unison::op::{self, CompressedEntry, CompressedIndexer, DecodeContext, DecodeIndexing, GemmOutput, PagedIndexCache, StepLimits, TokenIndexer, WindowedLatentAttention};

pub const ROWS: RowCountSource = RowCountSource::Tokens;
/// The output projection runs in groups: each row becomes o_groups rows.
pub const PROJECTION_GROUP_ROWS: RowCountSource = RowCountSource::Named("projection_group_rows");

const MAIN_STREAM: AsyncStream = AsyncStream::new("main");
const COMPRESSOR_STREAM: AsyncStream = AsyncStream::new("compressor");
const INDEXER_WEIGHTS_STREAM: AsyncStream = AsyncStream::new("indexer_weights");
const INDEXER_COMPRESSOR_STREAM: AsyncStream = AsyncStream::new("indexer_compressor");

const NORM_EPSILON: f64 = 1.0e-6;
const KV_BLOCK_SIZE: u32 = 256;
const PREFILL_CHUNK_SIZE: u32 = 4;
/// The ratio whose layers have an indexer.
const INDEXED_RATIO: u32 = 4;

/// Per-token fp8 quantization for a GEMM: one scale per 128 elements.
pub fn quantized(name: &str, input: Tensor) -> Tensor {
    op::fp8_per_token_group_quant(name, input, 128, "ue8m0_column_major")
}

/// FP8 linear: quantizes its input first.
pub fn fp8_linear(name: &str, input: Tensor, weight: Tensor) -> Tensor {
    let input = quantized(&format!("{name}.input_quant"), input);
    op::gemm(name, input, weight.transposed(), GemmOutput::New)
}

/// Runs region on the stream, beside the work that follows; runs it in place when streams are off.
fn issue<Output>(streams_on: bool, stream: AsyncStream, region: impl FnOnce() -> Output) -> (Option<dsl::AsyncHandle>, Output) {
    if streams_on {
        let (handle, output) = dsl::start_async(stream, region);
        (Some(handle), output)
    } else {
        (None, region())
    }
}

/// What a layer does in the engine.
#[derive(Clone, Copy, Debug)]
pub struct LayerRole {
    pub compress_ratio: u32,
    /// Decode attention builds its own chunk plan; otherwise it reuses the plan of an earlier layer with the same ratio.
    pub builds_plan: bool,
}

struct IndexerWeights {
    head_weights: Tensor,
    compressor: Tensor,
    query: Tensor,
}

pub struct AttentionBlock {
    role: LayerRole,
    limits: StepLimits,
    streams_on: bool,
    model: DeepseekV4ModelCfg,
    down: Tensor,
    query_up: Tensor,
    /// RMSNorm weights: [q_a, kv].
    latent_norms: [Tensor; 2],
    compressor: Option<Tensor>,
    indexer: Option<IndexerWeights>,
    output_down: Tensor,
    output_up: Tensor,
}

impl AttentionBlock {
    pub fn new(name: &str, model: &DeepseekV4ModelCfg, role: LayerRole, limits: StepLimits, streams_on: bool) -> Self {
        let weight = |local: &str, n: Dim, k: Dim, dtype: DType| dsl::parameter(&format!("{name}.{local}.weight"), vec![n, k], dtype);
        let fp8 = |local: &str, n: Dim, k: Dim| weight(local, n, k, DType::Fp8E4m3);
        let hidden = || model.hidden_size.clone();
        let heads_width = model.num_attention_heads.clone() * model.head_dim.clone();
        let indexed = role.compress_ratio == INDEXED_RATIO;
        // The compressor writes a value and a score per token; at ratio 4 the windows overlap, so it writes two of each.
        let copies = if indexed { 4 } else { 2 };
        AttentionBlock {
            down: fp8("q_a_kv", model.q_lora_rank.clone() + model.head_dim.clone(), hidden()),
            latent_norms: [("q_a_norm", &model.q_lora_rank), ("kv_norm", &model.head_dim)]
                .map(|(local, width)| dsl::parameter(&format!("{name}.{local}.weight"), vec![width.clone()], DType::Bf16)),
            query_up: fp8("q_b", heads_width.clone(), model.q_lora_rank.clone()),
            compressor: (role.compress_ratio > 1).then(|| weight("compressor", model.head_dim.clone() * copies, hidden(), DType::Bf16)),
            indexer: indexed.then(|| IndexerWeights {
                head_weights: fp8("indexer.head_weights", model.index_num_heads.clone(), hidden()),
                compressor: weight("indexer.compressor", model.index_head_dim.clone() * copies, hidden(), DType::Bf16),
                query: fp8("indexer.q_b", model.index_num_heads.clone() * model.index_head_dim.clone(), model.q_lora_rank.clone()),
            }),
            output_down: fp8("o_a", model.o_lora_rank.clone(), heads_width / model.o_groups.clone()),
            output_up: fp8("o_b", hidden(), model.o_groups.clone() * model.o_lora_rank.clone()),
            role,
            limits,
            streams_on,
            model: model.clone(),
        }
    }

    /// input is [rows, hidden], already mixed by mHC and normalized; the output has the same shape.
    pub fn forward(&self, input: Tensor) -> Tensor {
        let model = &self.model;
        // The input projection runs beside the compressor and indexer projections; the norm waits for all of them.
        let compressed = self.compressor.map(|weight| issue(self.streams_on, COMPRESSOR_STREAM, || op::gemm_fp32_output("attn.compressor", input, weight)));
        let indexer_inputs = self.indexer.as_ref().map(|weights| {
            // The weights projection reads the input the main projection quantized, so that quantization is not priced again.
            let head_weights = issue(self.streams_on, INDEXER_WEIGHTS_STREAM, || {
                let quantized = op::approximate_dtype("attn.indexer.input", input, DType::Fp8E4m3,
                    Approximation::PriceOnly("reuses the quantized input of attn.q_a_kv, whose price includes the quantization"));
                op::gemm("attn.indexer.head_weights", quantized, weights.head_weights.transposed(), GemmOutput::New)
            });
            (head_weights, issue(self.streams_on, INDEXER_COMPRESSOR_STREAM, || op::gemm_fp32_output("attn.indexer.compressor", input, weights.compressor)))
        });
        let packed = fp8_linear("attn.q_a_kv", input, self.down);
        let windows = [compressed.and_then(|(handle, _)| handle), indexer_inputs.and_then(|((handle, _), _)| handle), indexer_inputs.and_then(|(_, (handle, _))| handle)];
        windows.into_iter().flatten().for_each(dsl::wait);

        // The norm's q width is priced as the whole packed output (q plus kv), and kv is counted once more.
        let query_width = model.q_lora_rank.clone() + model.head_dim.clone();
        let norm_input = op::approximate_view("attn.norm_input", packed, vec![Extent::BatchRows(ROWS), Extent::Fixed(query_width.clone() + model.head_dim.clone())], DType::Bf16,
            Approximation::PriceOnly("the norm reads attn.q_a_kv's output, [q_lora_rank | head_dim] wide; it is priced head_dim wider"));
        dsl::define_parts(norm_input, &[("q", query_width), ("kv", model.head_dim.clone())]);
        let normed = op::dsa::q_kv_rms_norm("attn.q_kv_norm", norm_input, Some(self.latent_norms), NORM_EPSILON);
        dsl::define_parts(normed, &[("latent_query", model.q_lora_rank.clone()), ("key_value", model.head_dim.clone())]);
        let (latent_query, key_value) = (dsl::part(normed, "latent_query"), dsl::part(normed, "key_value"));

        // The main path, the compressor's cache write and the indexer run at the same time.
        let insert = || {
            let query = fp8_linear("attn.q_b", latent_query, self.query_up);
            op::qnorm_rope_kv_insert("attn.qnorm_rope_kv_insert", query, key_value, model.rope_dim.clone(), KV_BLOCK_SIZE, NORM_EPSILON)
        };
        let store = |projected| op::kv_compress_store("attn.compress_store", projected, CompressedEntry::Latent, self.role.compress_ratio, model.head_dim.clone(), model.rope_dim.clone(), KV_BLOCK_SIZE);
        let (query, indices) = match (compressed, &self.indexer, indexer_inputs) {
            (None, ..) => (insert(), None),
            (Some((_, projected)), None, _) => {
                let (stored, ()) = issue(self.streams_on, COMPRESSOR_STREAM, || store(projected));
                let query = insert();
                stored.into_iter().for_each(dsl::wait);
                (query, None)
            }
            (Some((_, projected)), Some(weights), Some(((_, head_weights), (_, index_state)))) => {
                let (inserted, query) = issue(self.streams_on, MAIN_STREAM, insert);
                let (stored, ()) = issue(self.streams_on, COMPRESSOR_STREAM, || store(projected));
                let indices = self.select_entries(weights, latent_query, head_weights, index_state);
                inserted.into_iter().chain(stored).for_each(dsl::wait);
                (query, Some(indices))
            }
            _ => unreachable!("a layer with an indexer has a compressor"),
        };

        let output = self.attend(query, indices);
        let rotated = op::inverse_rope_fp8_quant("attn.inverse_rope_quant", output);
        let grouped = vec![Extent::BatchRows(PROJECTION_GROUP_ROWS), Extent::Fixed(model.num_attention_heads.clone() * model.head_dim.clone() / model.o_groups.clone())];
        let latent = op::gemm("attn.o_a", op::reshape("attn.output_groups", rotated, grouped), self.output_down.transposed(), GemmOutput::New);
        let joined = vec![Extent::BatchRows(ROWS), Extent::Fixed(model.o_groups.clone() * model.o_lora_rank.clone())];
        fp8_linear("attn.o_b", op::reshape("attn.output_latent", latent, joined), self.output_up)
    }

    /// Selects each row's top-k compressed KV entries: writes index keys to the cache beside the query projection, scores, selects.
    fn select_entries(&self, weights: &IndexerWeights, latent_query: Tensor, head_weights: Tensor, index_state: Tensor) -> Tensor {
        let model = &self.model;
        let indexer = CompressedIndexer {
            heads: model.index_num_heads.clone(),
            head_dim: model.index_head_dim.clone(),
            rope_dim: model.rope_dim.clone(),
            top_k: model.selected_k,
            compress_ratio: self.role.compress_ratio,
            limits: self.limits,
        };
        let (stored, ()) = issue(self.streams_on, INDEXER_COMPRESSOR_STREAM, || {
            op::kv_compress_store("attn.indexer.compress_store", index_state, CompressedEntry::IndexKey, indexer.compress_ratio, indexer.head_dim.clone(), indexer.rope_dim.clone(), KV_BLOCK_SIZE)
        });
        let query = fp8_linear("attn.indexer.q_b", latent_query, weights.query);
        let (query, folded_weights) = op::index_query_rope_quant("attn.indexer.q_rope_quant", query, head_weights, &indexer);
        stored.into_iter().for_each(dsl::wait);
        let logits = op::compressed_index_logits_prefill("attn.indexer.prefill_logits", query, folded_weights, &indexer);
        let indices = op::compressed_index_topk_prefill("attn.indexer.prefill_topk", logits, &indexer);
        let paged = TokenIndexer {
            heads: indexer.heads.clone(),
            head_dim: indexer.head_dim.clone(),
            top_k: indexer.top_k,
            max_model_len: self.limits.max_model_len,
            cache: PagedIndexCache {
                block_size: KV_BLOCK_SIZE / indexer.compress_ratio,
                quant_block_size: model.index_head_dim.get(),
                cache_dtype: DType::Fp8E4m3,
                append_scale_format: "fp32_per_token",
                cache_format: "fp8_e4m3_ue8m0",
            },
            prefill_budget: None,
        };
        // Both kernels are priced at the longest context.
        let decode = DecodeIndexing {
            rows_per_request: 1,
            tokens_per_key: indexer.compress_ratio,
            logits_context: DecodeContext::Longest,
            topk_context: DecodeContext::Longest,
            logits_context_mode: "max_ragged",
            topk_context_mode: "max_ragged",
            page_mapping: "request_contiguous",
        };
        let logits = op::paged_index_logits_decode("attn.indexer.decode_logits", query, folded_weights, &paged, &decode);
        op::paged_index_topk_decode("attn.indexer.decode_topk", logits, indices, &paged, &decode);
        indices
    }

    fn attend(&self, query: Tensor, indices: Option<Tensor>) -> Tensor {
        let model = &self.model;
        let ratio = self.role.compress_ratio;
        let attention = WindowedLatentAttention {
            head_dim: model.head_dim.clone(),
            window_size: model.sliding_window,
            compress_ratio: ratio,
            selected_entries: model.selected_k,
            limits: self.limits,
        };
        // Decode's index buffer: the indexer's top-k, or without an indexer room for every compressed entry, padded to 128.
        let entry_capacity = match ratio {
            1 => 0,
            INDEXED_RATIO => model.selected_k,
            _ => self.limits.max_model_len.div_ceil(ratio).next_multiple_of(128),
        };
        let output = op::windowed_latent_attention_prefill("attn.prefill", query, indices, &attention, PREFILL_CHUNK_SIZE);
        op::windowed_latent_attention_decode("attn.decode", query, indices, output, &attention, entry_capacity, self.role.builds_plan);
        output
    }
}
