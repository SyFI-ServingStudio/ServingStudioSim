//! Sparse GQA (QSA): an indexer without weights of its own picks the token groups each row attends to, and attention reads only those.
//! One projection feeds both. It runs in the graph on the padded rows; everything up to the output projection runs outside it, on the
//! padded rows only when the full graph is replayed (vLLM v0.36.0 `models/qwen4_exp/nvidia/qsa.py`). In the target's layers and the first MTP pass a decode request has draft tokens + 1 rows, in the later
//! MTP passes one; the row count is a kernel config, given by query_len of [`SparseAttention::forward`].

use crate::config::Qwen4ExpModelCfg;
use crate::config::Qwen4ExpVllmParallel;
use op::compound::sparse_gqa_indexer::ring_tokens;
use kernel::Dim;
use language::batch::RowCountSource;
use language::dsl::{self, Extent, Tensor};
use op::{self, AttentionHeads, GemmOutput, PagedKvCache, SparseGqaDecode, SparseGqaIndexer};

use super::batch::{EAGER_ROWS, LAUNCHED_DECODES};
use super::{linear_weight, ACTIVATION};

pub struct SparseAttention {
    qkv_index_proj: Tensor,
    o_proj: Tensor,
    raw_key_ring: Tensor,
    heads: AttentionHeads,
    indexer: SparseGqaIndexer,
    cache: PagedKvCache,
}

impl SparseAttention {
    /// `weights` prefixes the weight names; `kv_block_size` is the page size set by the hybrid KV allocator.
    pub fn new(weights: &str, model: &Qwen4ExpModelCfg, parallel: &Qwen4ExpVllmParallel, kv_block_size: u32) -> Self {
        assert_eq!(model.indexer_kv_heads, 1, "the indexer kernels have only one key head");
        let hidden = Dim::param("hidden", model.hidden);
        let heads = AttentionHeads {
            query_heads: Dim::param("qsa_heads", model.qsa_heads),
            kv_heads: Dim::param("qsa_kv_heads", model.qsa_kv_heads),
            head_dim: Dim::param("qsa_head_dim", model.qsa_head_dim),
        };
        let query_width = heads.query_heads.clone() * heads.head_dim.clone();
        let kv_width = heads.kv_heads.clone() * heads.head_dim.clone();
        let index_width = (model.indexer_heads + model.indexer_kv_heads) * model.indexer_head_dim;
        let ring = ring_tokens(model.indexer_compress_ratio, parallel.draft_tokens);
        let ring_shape = vec![Extent::BatchRows(RowCountSource::Requests), Extent::Fixed(ring.into()), Extent::Fixed(model.indexer_head_dim.into())];
        SparseAttention {
            qkv_index_proj: linear_weight(&format!("{weights}.qsa.qkv_index_proj"), 2 * query_width.clone() + 2 * kv_width + Dim::from(index_width), hidden.clone()),
            o_proj: linear_weight(&format!("{weights}.qsa.o_proj"), hidden, query_width),
            raw_key_ring: dsl::request_state(&format!("{weights}.qsa.raw_key_ring"), ring_shape, ACTIVATION),
            heads,
            indexer: SparseGqaIndexer {
                query_heads: model.indexer_heads,
                head_dim: model.indexer_head_dim,
                compress_ratio: model.indexer_compress_ratio,
                token_topk: model.indexer_token_topk,
                max_model_len: parallel.max_model_len,
                kv_block_size,
                cache_dtype: parallel.indexer_kv_dtype.dtype(),
            },
            cache: PagedKvCache { dtype: parallel.kv_cache_dtype.dtype(), block_size: kv_block_size, layout: "NHD".to_string(), scale_granularity: "tensor".to_string() },
        }
    }

    pub fn forward(&self, input: Tensor, query_len: u32) -> Tensor {
        let packed = op::gemm("qsa.qkv_index_proj", input, self.qkv_index_proj.transposed(), GemmOutput::New);
        let packed = dsl::view_with_rows(packed, EAGER_ROWS, "qsa.eager_projection");
        let prepared = op::sparse_attention_prepare("qsa.prepare", packed, self.raw_key_ring, &self.heads, &self.cache, &self.indexer);
        let decode = SparseGqaDecode { query_len, launched_requests: LAUNCHED_DECODES };
        let selection = op::sparse_gqa_indexer("qsa.indexer", prepared.index_query, &self.indexer, decode);
        let attended = op::sparse_gqa_attention("qsa.attention", prepared.query, prepared.gate, selection, &self.heads, &self.cache, self.indexer.compress_ratio, RowCountSource::PaddedTokens, decode);
        op::gemm("qsa.o_proj", attended, self.o_proj.transposed(), GemmOutput::New)
    }
}
