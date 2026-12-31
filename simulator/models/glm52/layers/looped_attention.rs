//! Sparse MLA + DSA indexer as vLLM's nightly runs GLM-5.4 on Blackwell: an NVFP4 latent cache, fused launches around the attention
//! kernels, and a second bank of keys in the layers a loop runs again.
//!
//! ```text
//! input → quantize → fused_qkv_a ┬→ q norm + quantize → q_b ─→ q_absorb → query RoPE + quantize ┐
//!                                └→ KV norm + RoPE + cache write (side stream) ──────────────────┤
//!   layers with an indexer: key, head weights, query → scores → top-k ───────────────────────────┤
//!                                                      sparse attention → v_up → quantize → o_proj
//! ```
//! Attention, the indexer's scoring and v_up run on the rank's own rows; everything else runs on the step's graph rows
//! (`PaddedTokens`). In a whole-graph replay the two are equal ([`crate::batch::with_graph_rows`]).

use kernel::bridge::DType;
use kernel::Dim;
use language::batch::{BatchPredicate, RowCountSource};
use language::dsl::{self, AsyncStream, Extent, Stash, Tensor};
use op::compound::vllm_prefill_chunks::{FusedTopk, VllmPrefillBudget, VLLM_INDEXER_MAX_LOGITS_MB};
use op::{self, dsa::batched_gemm, DecodeIndexing, GemmOutput, IndexKey, IndexQuery, LaunchLog, PagedIndexCache, SparseDecodeContext, SparseLatentAttention, TokenIndexer};

use crate::batch::{has_rows, INDEXER_PREFILL};
use crate::loop_config::LoopedModelCfg;

/// How the engine stores the latent (`nvfp4_ds_mla`).
pub const LATENT_CACHE_DTYPE: DType = DType::Nvfp4E2m1;
/// Values that share a scale in the input of a linear layer, and the scales' layout.
pub const LINEAR_QUANT_GROUP: u32 = 128;
pub const LINEAR_SCALE_FORMAT: &str = "ue8m0_packed_int32";
/// In the attention batch: its decode requests alone.
pub const DECODE_REQUESTS: &str = "decode_requests";
/// In the attention batch: v_up quantizes its output in the same launch.
pub const VALUE_QUANTIZED_WITH_UP: &str = "value_quantized_with_up";

const CACHE_BLOCK_SIZE: u32 = 64;
/// The write of the KV cache, beside the query's norm.
const KV_WRITE_STREAM: AsyncStream = AsyncStream::new("kv_write");

#[derive(Clone, Copy)]
struct IndexerWeights {
    q_proj: Tensor,
    key: Tensor,
    head_weights: Tensor,
    key_norm: Tensor,
}

/// What a layer with an indexer selected, for the layers that share it.
#[derive(Clone, Copy, Stash)]
pub struct Selection {
    /// [rows, index_topk], as positions in the request.
    pub indices: Tensor,
    /// The same as cache slots, for a rank with only decode requests. With prefill requests each attention call maps its own.
    pub decode_slots: Tensor,
}

/// The keys attention reads.
#[derive(Clone, Copy)]
pub enum KeyBanks {
    /// The layer's cache at the selected tokens.
    Selected,
    /// Also the visit's own cache, at the last tokens: their positions [Tokens, window].
    SelectedAndWindow(Tensor),
}

pub struct NvfpCacheMlaBlock {
    pub input_norm: Tensor,
    fused_qkv_a: Tensor,
    q_a_norm: Tensor,
    kv_a_norm: Tensor,
    q_b: Tensor,
    q_absorb: Tensor,
    v_up: Tensor,
    o_proj: Tensor,
    indexer_weights: Option<IndexerWeights>,
    indexer: TokenIndexer,
    selected: SparseLatentAttention,
    window: SparseLatentAttention,
    /// Rows of a decode request: its drafts and the token they extend.
    verify_width: u32,
    heads: Dim,
    q_lora: Dim,
    kv_lora: Dim,
    nope: Dim,
    rope: Dim,
}

impl NvfpCacheMlaBlock {
    /// sm_count is the GPU's: the engine's choice of top-k kernel depends on it.
    pub fn new(layer: usize, looped: &LoopedModelCfg, max_model_len: u32, sm_count: u32, verify_width: u32) -> Self {
        let model = &looped.layers;
        let (hidden, heads) = (model.hidden_dim.clone(), model.num_attention_heads.clone());
        let (q_lora, kv_lora) = (model.q_lora_rank.clone(), model.kv_lora_rank.clone());
        let (nope, rope, v_head) = (model.qk_nope_head_dim.clone(), model.rope_dim.clone(), model.v_head_dim.clone());
        let (index_heads, index_head_dim) = (model.model_num_index_heads.clone(), model.index_head_dim.clone());
        let weight = |name: &str, shape: Vec<Dim>, dtype: DType| dsl::parameter(&format!("layers.{layer}.attention.{name}.weight"), shape, dtype);
        let budget = VllmPrefillBudget::new(1, u64::from(VLLM_INDEXER_MAX_LOGITS_MB) << 20, max_model_len)
            .with_fused_topk(FusedTopk { top_k: model.index_top_k, sm_count });
        let attention_over = |selected_k: u32| SparseLatentAttention {
            cache_dtype: LATENT_CACHE_DTYPE,
            latent_dim: kv_lora.clone(),
            rope_dim: rope.clone(),
            selected_k,
            softmax_scale_denominator: f64::from(nope.get() + rope.get()).sqrt().round() as u32,
            max_model_len,
            // In the capture (vLLM c314ea5e, 8x B200) this launch takes 7% longer at a 70k prefix than below 8k. Scattered
            // indices reproduce that; with the latest tokens the time does not depend on the prefix.
            prefill_index_distribution: op::UNIQUE_SCATTERED,
        };
        NvfpCacheMlaBlock {
            input_norm: weight("input_norm", vec![hidden.clone()], DType::Bf16),
            fused_qkv_a: weight("fused_qkv_a", vec![q_lora.clone() + kv_lora.clone() + rope.clone(), hidden.clone()], DType::Fp8E4m3),
            q_a_norm: weight("q_a_norm", vec![q_lora.clone()], DType::Bf16),
            kv_a_norm: weight("kv_a_norm", vec![kv_lora.clone()], DType::Bf16),
            q_b: weight("q_b", vec![heads.clone() * (nope.clone() + rope.clone()), q_lora.clone()], DType::Fp8E4m3),
            // The engine multiplies the two halves of kv_b per head, in bf16.
            q_absorb: weight("q_absorb", vec![heads.clone(), kv_lora.clone(), nope.clone()], DType::Bf16),
            v_up: weight("v_up", vec![heads.clone(), v_head.clone(), kv_lora.clone()], DType::Bf16),
            o_proj: weight("o_proj", vec![hidden.clone(), heads.clone() * v_head], DType::Fp8E4m3),
            indexer_weights: model.full_index_layers.contains(&(layer as u32)).then(|| IndexerWeights {
                q_proj: weight("indexer.q_proj", vec![index_heads.clone() * index_head_dim.clone(), q_lora.clone()], DType::Fp8E4m3),
                key: weight("indexer.key", vec![index_head_dim.clone(), hidden.clone()], DType::Fp8E4m3),
                head_weights: weight("indexer.head_weights", vec![index_heads.clone(), hidden], DType::Bf16),
                key_norm: weight("indexer.key_norm", vec![index_head_dim.clone()], DType::Bf16),
            }),
            indexer: TokenIndexer {
                heads: index_heads,
                head_dim: index_head_dim,
                top_k: model.index_top_k,
                max_model_len,
                cache: PagedIndexCache {
                    block_size: CACHE_BLOCK_SIZE,
                    quant_block_size: 128,
                    cache_dtype: DType::Fp8E4m3,
                    append_scale_format: "ue8m0",
                    cache_format: "page_planar_fp8_fp32_scale",
                },
                prefill_budget: Some(budget),
            },
            selected: attention_over(model.index_top_k),
            window: attention_over(looped.schedule.window),
            verify_width,
            heads,
            q_lora,
            kv_lora,
            nope,
            rope,
        }
    }

    pub fn computes_index(&self) -> bool {
        self.indexer_weights.is_some()
    }

    /// Call on the attention batch with the normalized input [PaddedTokens, hidden]. `selection` is the one to share; without it the
    /// layer computes its own. Returns the output [PaddedTokens, hidden] and the selection used.
    pub fn forward(&self, input: Tensor, selection: Option<Selection>, banks: KeyBanks) -> (Tensor, Selection) {
        let input = dsl::view_with_rows(input, RowCountSource::PaddedTokens, "attention.normed_rows");
        let has_graph_rows = has_rows(RowCountSource::PaddedTokens);
        let indexer = self.indexer_weights.filter(|_| selection.is_none());
        let (query, index_query, kv_written) = dsl::when(&has_graph_rows, || self.project(input, indexer.as_ref()));
        dsl::wait(kv_written);
        let selection = selection.unwrap_or_else(|| self.select_tokens(index_query.expect("the first layer computes its own top-k")));
        let has_own_rows = has_rows(RowCountSource::Tokens);
        let attended = dsl::when(&has_own_rows, || {
            let query = dsl::view_with_rows(query, RowCountSource::Tokens, "attention.own_query");
            match banks {
                KeyBanks::Selected => {
                    let slots = dsl::if_else(&BatchPredicate::has_prefill(), "attention.decode_slots",
                        || self.decode_cache_slots("attention.index_remap", selection.indices), || selection.decode_slots);
                    self.attend_bank("", query, selection.indices, slots, &self.selected)
                }
                KeyBanks::SelectedAndWindow(window) => self.attend_both_banks(query, &selection, window),
            }
        });
        let output = self.project_values(attended);
        (output, selection)
    }

    fn quantize(&self, name: &str, input: Tensor) -> Tensor {
        op::fp8_per_token_group_quant(name, input, LINEAR_QUANT_GROUP, LINEAR_SCALE_FORMAT)
    }

    /// Everything before attention. Returns the query, the indexer's query and the KV write to wait for.
    fn project(&self, input: Tensor, indexer: Option<&IndexerWeights>) -> (Tensor, Option<IndexQuery>, dsl::AsyncHandle) {
        let quantized = self.quantize("attention.input_quant", input);
        let compressed = op::gemm("attention.fused_qkv_a", quantized, self.fused_qkv_a.transposed(), GemmOutput::New);
        dsl::define_parts(compressed, &[("q", self.q_lora.clone()), ("latent", self.kv_lora.clone()), ("rope_key", self.rope.clone())]);
        let index_projections = indexer.map(|weights| {
            // The engine quantizes the same input again for this layer.
            let key_input = self.quantize("indexer.key_input_quant", input);
            let key = op::gemm("indexer.key", key_input, weights.key.transposed(), GemmOutput::New);
            (weights, IndexKey { key, norm: weights.key_norm }, op::gemm_fp32_output("indexer.head_weights", input, weights.head_weights))
        });
        let (kv_written, ()) = dsl::start_async(KV_WRITE_STREAM, || {
            op::mla_latent_norm_rope_cache_write("attention.kv_norm_rope_write", dsl::part(compressed, "latent"), dsl::part(compressed, "rope_key"), self.kv_a_norm,
                index_projections.as_ref().map(|&(_, key, _)| key), LATENT_CACHE_DTYPE);
        });
        let q_a = op::mla_query_norm_fp8_quant("attention.q_norm_quant", dsl::part(compressed, "q"), self.q_a_norm, LATENT_CACHE_DTYPE);
        let query = op::gemm("attention.q_b", q_a, self.q_b.transposed(), GemmOutput::New);
        dsl::define_parts(query, &[("nope", self.heads.clone() * self.nope.clone()), ("rope", self.heads.clone() * self.rope.clone())]);
        let index_query = index_projections.map(|(weights, _, head_weights)| IndexQuery {
            query: op::gemm("indexer.q_proj", q_a, weights.q_proj.transposed(), GemmOutput::New),
            head_weights,
        });
        let absorbed = batched_gemm("attention.q_absorb", dsl::part(query, "nope"), self.q_absorb);
        let (query, index_query) = op::mla_query_rope_fp8_quant("attention.query_rope_quant", absorbed, dsl::part(query, "rope"), self.heads.clone(), index_query);
        (query, index_query, kv_written)
    }

    /// Selects index_topk tokens for each of the rank's rows. The buffer's clear is part of the KV write.
    fn select_tokens(&self, index_query: IndexQuery) -> Selection {
        let indexer = &self.indexer;
        let own_rows = |value: Tensor, name: &str| dsl::view_with_rows(value, RowCountSource::Tokens, &format!("indexer.own_{name}"));
        let (query, head_weights) = (own_rows(index_query.query, "query"), own_rows(index_query.head_weights, "head_weights"));
        let indices = dsl::uninitialized_activation("indexer.indices", vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(Dim::param("index_topk", indexer.top_k))], DType::Fp32, false);
        // Decode requests come first in the engine's batch.
        let prefill_rows = |value: Tensor, name: &str| {
            let after_decode = dsl::view_rows_after(value, RowCountSource::DecodeRows, RowCountSource::PrefillTokens, &format!("{name}.after_decode"));
            dsl::on_batch(INDEXER_PREFILL, || dsl::view_leading_rows(after_decode, RowCountSource::Tokens, name))
        };
        let (prefill_query, prefill_weights, prefill_indices) =
            (prefill_rows(query, "indexer.prefill_query"), prefill_rows(head_weights, "indexer.prefill_weights"), prefill_rows(indices, "indexer.prefill_indices"));
        dsl::on_batch(INDEXER_PREFILL, || {
            op::gather_prefill_index_keys("indexer.prefill_key_gather", indexer);
            let logits = op::causal_tail_mqa_logits_with("indexer.prefill_logits", prefill_query, prefill_weights, indexer, LaunchLog::All);
            op::causal_tail_topk_with("indexer.prefill_topk", logits, prefill_indices, indexer, LaunchLog::All);
            op::fused_index_topk_prefill("indexer.prefill_logits_topk", prefill_query, prefill_weights, prefill_indices, indexer);
        });
        let decode = DecodeIndexing {
            rows_per_request: self.verify_width,
            tokens_per_key: 1,
            logits_context_mode: "uniform",
            topk_context_mode: "uniform_random",
            page_mapping: "unique_scattered",
        };
        dsl::when(&has_rows(RowCountSource::Tokens), || {
            let logits = op::paged_index_logits_decode("indexer.decode_logits", query, head_weights, indexer, &decode);
            op::paged_index_topk_decode("indexer.decode_topk", logits, indices, indexer, &decode);
        });
        let decode_slots = dsl::when(&BatchPredicate::has_prefill().negated(), || self.decode_cache_slots("indexer.index_remap", indices));
        Selection { indices, decode_slots }
    }

    /// The decode requests' token indices [Tokens, k] as cache slots.
    fn decode_cache_slots(&self, name: &str, indices: Tensor) -> Tensor {
        let decode_rows = dsl::view_leading_rows(indices, RowCountSource::DecodeRows, &format!("{name}.decode_rows"));
        dsl::on_batch(DECODE_REQUESTS, || {
            let rows = dsl::view_with_rows(decode_rows, RowCountSource::Tokens, &format!("{name}.rows"));
            op::sparse_index_remap(name, rows, self.indexer.max_model_len, CACHE_BLOCK_SIZE, self.verify_width)
        })
    }

    /// Attention over one bank: a launch for the prefill requests and one for the decode requests. Returns [Tokens, heads·kv_lora].
    fn attend_bank(&self, suffix: &str, query: Tensor, indices: Tensor, decode_slots: Tensor, bank: &SparseLatentAttention) -> Tensor {
        let prefill = if bank.selected_k == self.selected.selected_k { op::sparse_mla_prefill } else { op::sparse_mla_window_prefill };
        let attended = prefill(&format!("attention.sparse_prefill{suffix}"), query, indices, self.heads.clone(), bank);
        op::sparse_mla_spec_verify_with(&format!("attention.sparse_decode{suffix}"), query, decode_slots, attended, self.heads.clone(), bank, self.verify_width, SparseDecodeContext::MeanPlusDeviation);
        // The engine runs the two kinds of requests into buffers of their own and joins them.
        dsl::if_else(&BatchPredicate::has_prefill(), &format!("attention.joined{suffix}"), || {
            dsl::if_else(&has_rows(RowCountSource::DecodeRows), &format!("attention.joined_rows{suffix}"), || {
                let width = self.heads.clone() * self.kv_lora.clone();
                op::elementwise(&format!("attention.join_requests{suffix}"), &[attended], vec![width], DType::Bf16)
            }, || attended)
        }, || attended)
    }

    /// With prefill requests, attention over each bank and a merge of the two; a batch of decode requests reads both banks in one launch.
    fn attend_both_banks(&self, query: Tensor, selection: &Selection, window_indices: Tensor) -> Tensor {
        dsl::if_else(&BatchPredicate::has_prefill(), "attention.attended", || {
            let selected_slots = self.decode_cache_slots("attention.index_remap", selection.indices);
            let selected = self.attend_bank("", query, selection.indices, selected_slots, &self.selected);
            let window_slots = self.decode_cache_slots("attention.index_remap_window", window_indices);
            let window = self.attend_bank("_window", query, window_indices, window_slots, &self.window);
            op::merge_key_banks("attention.merge_banks", selected, window, self.heads.clone())
        }, || {
            let width = self.heads.clone() * self.kv_lora.clone();
            let attended = dsl::uninitialized_activation("attention.decode_attended", vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(width)], DType::Bf16, false);
            let both = SparseLatentAttention { selected_k: self.selected.selected_k + self.window.selected_k, ..self.selected.clone() };
            op::sparse_mla_spec_verify_with("attention.sparse_decode_two_banks", query, selection.decode_slots, attended, self.heads.clone(), &both, self.verify_width, SparseDecodeContext::MeanPlusDeviation);
            attended
        })
    }

    /// v_up, the quantization of its output and o_proj. The two first are one launch in a whole-graph replay of more than two rows.
    fn project_values(&self, attended: Tensor) -> Tensor {
        let graph_rows = |value: Tensor, name: &str| dsl::view_with_rows(value, RowCountSource::PaddedTokens, name);
        let (has_own_rows, has_graph_rows) = (has_rows(RowCountSource::Tokens), has_rows(RowCountSource::PaddedTokens));
        let value = dsl::if_else(&BatchPredicate::flag(VALUE_QUANTIZED_WITH_UP), "attention.quantized_value",
            || graph_rows(dsl::when(&has_own_rows, || op::batched_gemm_group_fp8_quant("attention.v_up_quant", attended, self.v_up)), "attention.fused_output_rows"),
            || {
                let value = graph_rows(dsl::when(&has_own_rows, || batched_gemm("attention.v_up", attended, self.v_up)), "attention.output_rows");
                dsl::when(&has_graph_rows, || self.quantize("attention.o_proj_input_quant", value))
            });
        dsl::when(&has_graph_rows, || op::gemm("attention.o_proj", value, self.o_proj.transposed(), GemmOutput::New))
    }
}
