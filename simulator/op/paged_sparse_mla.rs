//! Latent attention that reads its sliding window, and the compressed keys an indexer selected, in place from paged caches → L1
//! `paged_sparse_mla`.

use kernel::bridge::DType;
use kernel::kernels::{PagedQueryRows, PagedSparseMlaKernelConfig, PagedSparseMlaKernelInput, PagedSparseMlaSpec, SwaVisibility};
use kernel::Dim;
use language::batch::IterationBatch;
use language::dsl::{self, Extent, NewOutput, Tensor};
use crate::SingleKernelOp;

/// The heads and caches of one attention layer, and the rows a call can have.
#[derive(Clone, Debug)]
pub struct PagedLatentAttention {
    pub query_rows: PagedQueryRows,
    pub max_model_len: u32,
    /// Query heads of this rank. The query tensor is wider when the engine pads it for the kernel.
    pub num_heads: Dim,
    pub head_dim: Dim,
    pub value_dim: Dim,
    pub window: u32,
    pub window_index_capacity: u32,
    pub visibility: SwaVisibility,
    /// Tokens of the sliding-window cache.
    pub window_pool_tokens: u32,
    pub page_size: u32,
    pub cache_dtype: DType,
}

/// The compressed keys a layer reads besides its window.
#[derive(Clone, Copy, Debug)]
pub struct CompressedKeys {
    /// The selection of the last index call [rows, top_k].
    pub indices: Tensor,
    pub compress_ratio: u32,
}

/// query [rows, padded heads·head_dim] → [rows, num_heads·value_dim]. The decode requests or the prefill chunks of the batch, whichever it
/// has: an engine that mixes them runs another kernel.
pub fn paged_sparse_mla(name: &str, query: Tensor, compressed: Option<CompressedKeys>, attention: &PagedLatentAttention) -> Tensor {
    let info = dsl::tensor_info(query);
    let width = info.last_fixed_dimension().clone();
    assert_eq!(width.get() % attention.head_dim.get(), 0, "{name}: {} is not a whole number of heads", info.name);
    let description = PagedSparseMla {
        config: PagedSparseMlaKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            query_rows: attention.query_rows,
            max_model_len: attention.max_model_len,
            num_heads: attention.num_heads.clone(),
            padded_query_heads: width / attention.head_dim.clone(),
            head_dim: attention.head_dim.clone(),
            value_dim: attention.value_dim.clone(),
            swa_window: attention.window,
            swa_index_capacity: attention.window_index_capacity,
            swa_visibility: attention.visibility,
            swa_pool_tokens: attention.window_pool_tokens,
            compress_ratio: compressed.map_or(0, |keys| keys.compress_ratio),
            extra_index_capacity: compressed.map_or(0, |keys| keys.indices.last_dim().get()),
            page_size: attention.page_size,
            q_dtype: info.dtype,
            cache_dtype: attention.cache_dtype,
        },
    };
    let output = NewOutput {
        name: format!("{name}.output"),
        shape: vec![info.shape[0].clone(), Extent::Fixed(attention.num_heads.clone() * attention.value_dim.clone())],
        dtype: info.dtype,
    };
    let reads = [query].into_iter().chain(compressed.map(|keys| keys.indices)).collect();
    dsl::record_op(name, Box::new(description), reads, vec![output], vec![])[0]
}

#[derive(Clone, Debug)]
struct PagedSparseMla {
    config: PagedSparseMlaKernelConfig,
}

impl SingleKernelOp for PagedSparseMla {
    type Spec = PagedSparseMlaSpec;

    fn config(&self) -> &PagedSparseMlaKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> PagedSparseMlaKernelInput {
        let rows_context_pairs = match self.config.query_rows {
            PagedQueryRows::PerRequest { .. } => batch.decode_requests.iter().map(|request| (request.query_len, request.kv_len - request.query_len)).collect(),
            PagedQueryRows::OneRequest { .. } => batch.prefill_chunk_pairs.iter().map(|&(prefix, append)| (append, prefix)).collect(),
        };
        PagedSparseMlaKernelInput { rows_context_pairs }
    }
    fn launches(&self, batch: &IterationBatch) -> bool {
        match self.config.query_rows {
            PagedQueryRows::PerRequest { .. } => !batch.decode_requests.is_empty(),
            PagedQueryRows::OneRequest { .. } => !batch.prefill_chunk_pairs.is_empty(),
        }
    }
}

#[cfg(test)]
mod tests {
    use language::batch::DecodeRequest;
    use super::*;

    fn op(query_rows: PagedQueryRows) -> PagedSparseMla {
        PagedSparseMla {
            config: PagedSparseMlaKernelConfig {
                backends: vec![], gpu_name: "gpu".into(), query_rows, max_model_len: 1 << 20, num_heads: 16.into(), padded_query_heads: 16.into(), head_dim: 512.into(),
                value_dim: 512.into(), swa_window: 128, swa_index_capacity: 384, swa_visibility: SwaVisibility::Causal, swa_pool_tokens: 49_664, compress_ratio: 0,
                extra_index_capacity: 0, page_size: 256, q_dtype: DType::Bf16, cache_dtype: DType::Fp8E4m3,
            },
        }
    }

    #[test]
    fn each_request_gives_its_rows_and_the_tokens_before_them() {
        let decode = IterationBatch { decode_requests: vec![DecodeRequest { kv_len: 107, query_len: 7, committed_rows: 3 }], ..Default::default() };
        let prefill = IterationBatch { prefill_chunk_pairs: vec![(4096, 28)], ..Default::default() };
        let (verify, chunk) = (op(PagedQueryRows::PerRequest { rows: 7, max_requests: 16 }), op(PagedQueryRows::OneRequest { max_rows: 2048 }));
        assert_eq!(verify.input(&decode).rows_context_pairs, [(7, 100)]);
        assert_eq!(chunk.input(&prefill).rows_context_pairs, [(28, 4096)]);
        assert!(verify.launches(&decode) && !verify.launches(&prefill) && chunk.launches(&prefill) && !chunk.launches(&decode));
    }
}
