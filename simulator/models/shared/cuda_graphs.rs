//! The CUDA graphs vLLM's V2 model runner captures, and which one a step replays
//! (`vllm/v1/worker/gpu/cudagraph_utils.py`, `CudaGraphManager`).
//!
//! The engine has two lists. A uniform decode step (every request has the same number of rows) takes a graph by its request count
//! (`decode_cudagraph_capture_request_sizes`); any other step takes one by its token count (`prefill_cudagraph_capture_token_sizes`).
//! One list cannot say both: 7 requests of 9 rows run as 8 requests, 72 rows, even if there is a 64-token graph.

use language::dsl::Approximation;

/// Marks routed experts that are given expert ids: a graph's padding rows have id -1 (`router/base_router.py`, `get_moe_padding_mask`) and
/// are not in the priced row count. The numbers are `nvfp4_fused_moe`, `flashinfer_trtllm_routed_sm100`, on B200 in vLLM's 0.36.0
/// image: GLM-5.2, GLM-5.3-Flash and Kimi shapes, 1 to 33 real rows in graphs of 32, 64 and 128 (56 points).
/// A kernel that selects the experts itself routes padding like any row, and needs no mark.
pub const PADDING_PRICED_AS_FREE: Approximation = Approximation::PriceOnly(
    "a graph's padding rows, which go to no expert, are priced as free; measured, the price is too low by 4.4% (median) and at most 28%: worst with one real row (15-19% in a graph of 32, 25-28% in 128), near zero from 9 real rows in 32");

/// How vLLM's MRV2 runner launches a step (`v1/worker/gpu/cudagraph_utils.py`
/// `CudaGraphManager.dispatch`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphMode {
    /// A uniform decode batch replays the FULL graph of its padded request count.
    Full,
    /// Any other batch up to the capture limit replays the PIECEWISE graph of
    /// its padded token count.
    Piecewise,
    /// Larger batches run eager at their own size.
    Eager,
}

/// The two lists of one deployment.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CudaGraphs {
    /// PIECEWISE token sizes, ascending; the last one is the capture limit.
    token_sizes: Vec<u32>,
    /// Per decode query length, the FULL graphs' request counts, ascending.
    decode: Vec<(u32, Vec<u32>)>,
}

fn ascending(sizes: impl Iterator<Item = u32>) -> Vec<u32> {
    let mut sizes: Vec<u32> = sizes.filter(|&size| size > 0).collect();
    sizes.sort_unstable();
    sizes.dedup();
    sizes
}

impl CudaGraphs {
    /// From the engine's own two options. An empty list has no graph of its kind.
    pub fn from_split_sizes(prefill_token_sizes: &[u32], decode_request_sizes: &[u32], decode_query_len: u32) -> Self {
        CudaGraphs {
            token_sizes: ascending(prefill_token_sizes.iter().copied()),
            decode: vec![(decode_query_len, ascending(decode_request_sizes.iter().copied()))],
        }
    }

    /// From the older single `--cudagraph-capture-sizes`, which the engine splits itself (`config/vllm.py`
    /// `_split_cudagraph_capture_sizes`, `config/compilation.py` `decode_cudagraph_capture_shapes`). Empty: no graphs.
    pub fn from_shared_sizes(capture_sizes: &[u32], max_num_seqs: u32, decode_query_lens: &[u32]) -> Self {
        let token_sizes = ascending(capture_sizes.iter().copied());
        let max_tokens = token_sizes.last().copied().unwrap_or(0);
        let query_lens = || decode_query_lens.iter().copied().filter(|&q| q > 0);
        // The request counts each query length rounds the shared sizes up to, within the shared bound.
        let request_sizes = ascending(token_sizes.iter().flat_map(|&size| {
            query_lens().filter(move |&q| size.div_ceil(q) * q <= max_tokens).map(move |q| size.div_ceil(q).min(max_num_seqs))
        }));
        // Per query length up to the most requests it holds; the first size above the limit is captured at it.
        let decode = query_lens()
            .map(|q| {
                let limit = max_num_seqs.min(max_tokens / q);
                let reachable = request_sizes.partition_point(|&n| n < limit) + 1;
                (q, ascending(request_sizes.iter().take(reachable).map(|&n| n.min(limit))))
            })
            .collect();
        CudaGraphs { token_sizes, decode }
    }

    /// The largest PIECEWISE graph (0 when nothing is captured).
    pub fn max_tokens(&self) -> u32 {
        self.token_sizes.last().copied().unwrap_or(0)
    }

    /// The most rows any graph runs.
    pub fn max_rows(&self) -> u32 {
        let decode = self.decode.iter().map(|(q, sizes)| q * sizes.last().copied().unwrap_or(0));
        decode.chain([self.max_tokens()]).max().unwrap_or(0)
    }

    /// The PIECEWISE graph a batch of `tokens` pads to, `None` past the limit.
    pub fn piecewise_rows(&self, tokens: u32) -> Option<u32> {
        self.token_sizes.get(self.token_sizes.partition_point(|&size| size < tokens)).copied()
    }

    /// The FULL decode graphs' request counts for query length `q`.
    pub fn decode_request_sizes(&self, q: u32) -> &[u32] {
        self.decode.iter().find(|(query_len, _)| *query_len == q).map_or(&[], |(_, sizes)| sizes.as_slice())
    }

    /// The request count of the smallest FULL graph that holds a uniform batch of `requests` requests with `q` rows each, or `None`.
    pub fn full_decode_requests(&self, requests: u32, q: u32) -> Option<u32> {
        let sizes = self.decode_request_sizes(q);
        sizes.get(sizes.partition_point(|&n| n < requests)).copied().filter(|_| requests > 0)
    }

    /// The graph a step of `query_lens` (one entry per request) launches and the rows it runs. A step is a uniform decode when every
    /// request has exactly `uniform_query_len` rows.
    pub fn step_graph(&self, query_lens: &[u32], uniform_query_len: u32) -> (GraphMode, u32) {
        let tokens: u32 = query_lens.iter().sum();
        if query_lens.iter().all(|&q| q == uniform_query_len) {
            if let Some(padded) = self.full_decode_requests(query_lens.len() as u32, uniform_query_len) {
                return (GraphMode::Full, padded * uniform_query_len);
            }
        }
        match self.piecewise_rows(tokens) {
            Some(rows) if tokens > 0 => (GraphMode::Piecewise, rows),
            _ => (GraphMode::Eager, tokens),
        }
    }

    /// The graph data-parallel ranks agree on (`vllm/v1/worker/gpu/dp_utils.py`, `sync_cudagraph_and_dp_padding`), from each rank's
    /// `query_lens`: eager at their own rows if any rank is, otherwise every rank pads to the graph of the busiest one, a FULL one only
    /// if every rank has a uniform decode. An idle rank passes its dummy batch.
    pub fn data_parallel_step(&self, query_lens: &[Vec<u32>], uniform_query_len: u32) -> (GraphMode, Vec<u32>) {
        let steps: Vec<(GraphMode, u32)> = query_lens.iter().map(|lens| self.step_graph(lens, uniform_query_len)).collect();
        let tokens = || query_lens.iter().map(|lens| lens.iter().sum::<u32>());
        if steps.iter().any(|&(mode, _)| mode == GraphMode::Eager) {
            return (GraphMode::Eager, tokens().collect());
        }
        let busiest = tokens().max().unwrap_or(0);
        let (mode, rows) = match self.piecewise_rows(busiest) {
            _ if steps.iter().all(|&(mode, _)| mode == GraphMode::Full) => (GraphMode::Full, steps.iter().map(|&(_, rows)| rows).max().unwrap_or(0)),
            Some(rows) => (GraphMode::Piecewise, rows),
            // One rank's FULL graph holds more tokens than any PIECEWISE one: no graph fits, but the ranks have agreed on the size.
            None => (GraphMode::Eager, busiest),
        };
        (mode, vec![rows; steps.len()])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sizes of an Ergo server (`max_prefill_cudagraph_capture_tokens` 8192, `max_decode_cudagraph_capture_requests` 64), shortened.
    fn split() -> CudaGraphs {
        CudaGraphs::from_split_sizes(&[1, 2, 4, 8, 64, 80, 1024], &[1, 2, 3, 4, 5, 6, 8, 64], 9)
    }

    /// 7 requests of 9 rows run the 8-request graph although a 64-token graph would hold them; the same rows with a prompt chunk go by
    /// tokens.
    #[test]
    fn a_uniform_decode_pads_by_requests_and_any_other_step_by_tokens() {
        let graphs = split();
        assert_eq!(graphs.step_graph(&[9; 7], 9), (GraphMode::Full, 72));
        assert_eq!(graphs.step_graph(&[9, 9, 9, 9, 9, 9, 8], 9), (GraphMode::Piecewise, 64));
        assert_eq!(graphs.step_graph(&[1000], 9), (GraphMode::Piecewise, 1024));
        assert_eq!(graphs.step_graph(&[1025], 9), (GraphMode::Eager, 1025));
        assert_eq!(CudaGraphs::from_split_sizes(&[], &[], 9).step_graph(&[9; 7], 9), (GraphMode::Eager, 63));
        assert_eq!(graphs.max_rows(), 1024);
    }

    #[test]
    fn data_parallel_ranks_share_the_busiest_ranks_graph() {
        let graphs = split();
        let step = |ranks: &[Vec<u32>]| graphs.data_parallel_step(ranks, 9);
        assert_eq!(step(&[vec![9; 7], vec![9]]), (GraphMode::Full, vec![72, 72]));
        assert_eq!(step(&[vec![9; 7], vec![70]]), (GraphMode::Piecewise, vec![80, 80]));
        assert_eq!(step(&[vec![9; 7], vec![2000]]), (GraphMode::Eager, vec![63, 2000]));
        let graphs = CudaGraphs::from_split_sizes(&[64], &[64], 9);
        assert_eq!(graphs.data_parallel_step(&[vec![9; 60], vec![10]], 9), (GraphMode::Eager, vec![540, 540]));
    }
}
