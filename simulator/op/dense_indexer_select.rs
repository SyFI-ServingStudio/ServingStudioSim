//! Top-k index selection over the dense keys of every request, one call per index layer → L1 `dense_indexer_select_decode`,
//! `dense_indexer_select_prefill`. The kinds cover scoring, the block search and the top-k together.

use kernel::kernels::{
    DenseIndexSelection, DenseIndexerSelectDecodeKernelConfig, DenseIndexerSelectDecodeKernelInput, DenseIndexerSelectDecodeSpec, DenseIndexerSelectPrefillKernelConfig,
    DenseIndexerSelectPrefillKernelInput, DenseIndexerSelectPrefillSpec,
};
use kernel::bridge::DType;
use kernel::Dim;
use language::batch::IterationBatch;
use language::dsl::{self, Extent, NewOutput, Tensor};
use crate::SingleKernelOp;

/// One index layer.
#[derive(Clone, Debug)]
pub struct DenseTokenIndexer {
    pub head_dim: Dim,
    /// Tokens per key.
    pub compress_ratio: u32,
    pub top_k: u32,
    pub candidate_blocks: u32,
    pub block_size: u32,
    /// Longest context the call sees.
    pub max_context_len: u32,
}

/// The decode requests of one call.
#[derive(Clone, Copy, Debug)]
pub struct DecodeIndexRequests {
    pub rows_per_request: u32,
    pub max_requests: u32,
    /// Columns of the engine's key-location table, which it may be longer than any context.
    pub context_capacity: u32,
}

/// Where the call gets its candidate blocks, or whom it gives them to. Block ids are [rows, candidate_blocks].
#[derive(Clone, Copy, Debug)]
pub enum CandidateBlockUse {
    /// Scores every key; no blocks.
    AllKeys,
    /// Scores every key, and also returns its best blocks for the layers after it.
    Publish,
    /// Scores the keys of these blocks only.
    Within(Tensor),
}

impl CandidateBlockUse {
    fn selection(self) -> DenseIndexSelection {
        match self {
            CandidateBlockUse::AllKeys => DenseIndexSelection::AllKeys,
            CandidateBlockUse::Publish => DenseIndexSelection::PublishBlocks,
            CandidateBlockUse::Within(_) => DenseIndexSelection::WithinBlocks,
        }
    }
}

/// The keys each row attends to [rows, top_k], and the published blocks if the call has any. Ids are int32, held as Fp32 for their 4 bytes.
#[derive(Clone, Copy, Debug)]
pub struct SelectedKeys {
    pub indices: Tensor,
    pub blocks: Option<Tensor>,
}

/// Decode and draft verification: every request of the batch has `requests.rows_per_request` rows. query [rows, heads·head_dim],
/// head_weights [rows, heads].
pub fn dense_indexer_select_decode(name: &str, query: Tensor, head_weights: Tensor, indexer: &DenseTokenIndexer, requests: DecodeIndexRequests, blocks: CandidateBlockUse) -> SelectedKeys {
    let description = SelectDecode {
        config: DenseIndexerSelectDecodeKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            rows_per_request: requests.rows_per_request,
            max_requests: requests.max_requests,
            context_capacity: requests.context_capacity,
            max_context_len: indexer.max_context_len,
            num_heads: num_heads(name, query, head_weights, indexer),
            head_dim: indexer.head_dim.clone(),
            compress_ratio: indexer.compress_ratio,
            top_k: indexer.top_k,
            candidate_blocks: indexer.candidate_blocks,
            block_size: indexer.block_size,
            selection: blocks.selection(),
            dtype: query.dtype(),
        },
    };
    record(name, description, query, head_weights, indexer, blocks)
}

/// The rows of prefill chunks. `max_query_rows` is the most rows the deployment gives the call.
pub fn dense_indexer_select_prefill(name: &str, query: Tensor, head_weights: Tensor, indexer: &DenseTokenIndexer, max_query_rows: u32, blocks: CandidateBlockUse) -> SelectedKeys {
    let description = SelectPrefill {
        config: DenseIndexerSelectPrefillKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            max_query_rows,
            max_context_len: indexer.max_context_len,
            num_heads: num_heads(name, query, head_weights, indexer),
            head_dim: indexer.head_dim.clone(),
            compress_ratio: indexer.compress_ratio,
            top_k: indexer.top_k,
            candidate_blocks: indexer.candidate_blocks,
            block_size: indexer.block_size,
            selection: blocks.selection(),
            dtype: query.dtype(),
        },
    };
    record(name, description, query, head_weights, indexer, blocks)
}

fn num_heads(name: &str, query: Tensor, head_weights: Tensor, indexer: &DenseTokenIndexer) -> Dim {
    let heads = head_weights.last_dim();
    assert_eq!(query.last_dim().get(), heads.get() * indexer.head_dim.get(), "{name}: the query must be heads·head_dim wide");
    heads
}

fn record(name: &str, description: impl language::op_description::OpDescription + 'static, query: Tensor, head_weights: Tensor, indexer: &DenseTokenIndexer, blocks: CandidateBlockUse)
    -> SelectedKeys {
    let ids = |local: &str, width: u32| NewOutput { name: format!("{name}.{local}"), shape: vec![query.shape()[0].clone(), Extent::Fixed(Dim::lit(width))], dtype: DType::Fp32 };
    let mut reads = vec![query, head_weights];
    let mut outputs = vec![ids("indices", indexer.top_k)];
    match blocks {
        CandidateBlockUse::AllKeys => {}
        CandidateBlockUse::Publish => outputs.push(ids("candidate_blocks", indexer.candidate_blocks)),
        CandidateBlockUse::Within(published) => reads.push(published),
    }
    let written = dsl::record_op(name, Box::new(description), reads, outputs, vec![]);
    SelectedKeys { indices: written[0], blocks: written.get(1).copied() }
}

#[derive(Clone, Debug)]
struct SelectDecode {
    config: DenseIndexerSelectDecodeKernelConfig,
}

impl SingleKernelOp for SelectDecode {
    type Spec = DenseIndexerSelectDecodeSpec;

    fn config(&self) -> &DenseIndexerSelectDecodeKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> DenseIndexerSelectDecodeKernelInput {
        for request in &batch.decode_requests {
            assert_eq!(request.query_len, self.config.rows_per_request, "every request of an index call has the same rows");
        }
        DenseIndexerSelectDecodeKernelInput { context_lens: batch.decode_kv_lens() }
    }
    fn launches(&self, batch: &IterationBatch) -> bool {
        !batch.decode_requests.is_empty()
    }
}

#[derive(Clone, Debug)]
struct SelectPrefill {
    config: DenseIndexerSelectPrefillKernelConfig,
}

impl SingleKernelOp for SelectPrefill {
    type Spec = DenseIndexerSelectPrefillSpec;

    fn config(&self) -> &DenseIndexerSelectPrefillKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> DenseIndexerSelectPrefillKernelInput {
        DenseIndexerSelectPrefillKernelInput { query_context_pairs: batch.prefill_chunk_pairs.iter().map(|&(prefix, append)| (append, prefix + append)).collect() }
    }
    fn launches(&self, batch: &IterationBatch) -> bool {
        !batch.prefill_chunk_pairs.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use language::batch::{DecodeRequest, IterationBatch, RowCountSource};
    use super::*;

    fn indexer() -> DenseTokenIndexer {
        DenseTokenIndexer { head_dim: 128.into(), compress_ratio: 2, top_k: 512, candidate_blocks: 2048, block_size: 8, max_context_len: 1 << 20 }
    }

    /// The recorded calls of a layer that publishes blocks and one that reads them.
    #[test]
    fn a_reader_takes_the_publishers_blocks() {
        let recording = dsl::record("gpu", || {
            dsl::begin_program("forward".into());
            let input = |name: &str, width: u32| dsl::input_port(name, vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(width.into())], DType::Bf16, false);
            let (query, weights) = (input("query", 32 * 128), input("weights", 32));
            let published = dense_indexer_select_prefill("publish", query, weights, &indexer(), 2048, CandidateBlockUse::Publish);
            let blocks = published.blocks.expect("a publisher returns its blocks");
            assert_eq!((blocks.last_dim().get(), published.indices.last_dim().get()), (2048, 512));
            let selected = dense_indexer_select_prefill("within", query, weights, &indexer(), 2048, CandidateBlockUse::Within(blocks));
            assert!(selected.blocks.is_none());
            dsl::output_port("indices", vec![published.indices, selected.indices]);
            dsl::end_program();
        });
        let [publish, within] = ["publish", "within"].map(|name| recording.calls.iter().find(|call| call.name == name).expect("the call is recorded"));
        assert!(within.reads.contains(&publish.writes[1]));
    }

    #[test]
    fn inputs_count_the_rows_of_this_step_in_the_context() {
        let config = DenseIndexerSelectPrefillKernelConfig {
            backends: vec![], gpu_name: "gpu".into(), max_query_rows: 2048, max_context_len: 1 << 20, num_heads: 32.into(), head_dim: 128.into(), compress_ratio: 2,
            top_k: 512, candidate_blocks: 2048, block_size: 8, selection: DenseIndexSelection::AllKeys, dtype: DType::Bf16,
        };
        let op = SelectPrefill { config };
        let batch = IterationBatch { prefill_chunk_pairs: vec![(0, 100), (4096, 28)], ..Default::default() };
        assert_eq!(op.input(&batch).query_context_pairs, [(100, 100), (28, 4124)]);
        let decode = IterationBatch { decode_requests: vec![DecodeRequest { kv_len: 107, query_len: 7, committed_rows: 3 }], ..Default::default() };
        assert!(op.launches(&batch) && !op.launches(&decode));
    }
}
