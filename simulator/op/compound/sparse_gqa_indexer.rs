//! Sparse-GQA indexer compound op: one step's token selection for a sparse
//! GQA attention layer whose indexer scores compressed keys (one pooled key per
//! `compress_ratio` tokens) and keeps the top `token_topk / compress_ratio`
//! groups per query row. The queries come normalized and rotated.
//!
//! Four fixed leaves, in launch order:
//!
//! ```text
//! logits_decode     sparse_indexer_logits_decode   the uniform decode/verify batch, one launch
//! topk_decode       sparse_indexer_topk            the same rows
//! logits_prefill    sparse_indexer_logits_prefill  aggregating: one cell per prefill chunk
//! topk_prefill      dsa_topk_prefill               the prefill rows, one launch
//! ```
//!
//! The decode rows lead the batch and share one query length; the prefill rows
//! follow (vLLM v0.36.0 `models/qwen4_exp/nvidia/qsa_indexer.py:409-443`). The
//! attention reads the selected groups directly, so nothing expands them.
//!
//! A row at 0-based position `p` sees `(p + 1) / compress_ratio` complete
//! groups (`common/qsa_cache.py` `visible_blocks`). The decode logits launch
//! scores every request over the padded page-table row, `logits_width` columns:
//! `ceil(max_model_len / kv_block_size) · kv_block_size / compress_ratio`
//! (32800 at 131072 tokens and 3200-token blocks); the top-k picks its engine by
//! that width. Both are priced at the mean complete-group count of the requests.
//! The prefill selection is one launch over all prefill rows, each scoring from
//! key 0; it is priced as one chunk of that many rows whose mean row sees as
//! many keys as theirs. The framework cuts a prefill step whose logits pass
//! `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` (at least 4096 rows at the widest row)
//! into several launches; that cut is not modeled.

use std::sync::Arc;

use crate::OpLaunches;
use kernel::bridge::DType;
use kernel::kernels::{
    DsaPersistentTopkDecodeKernelConfig, DsaPersistentTopkDecodeKernelInput, DsaTopkPrefillKernel,
    DsaTopkPrefillKernelConfig, DsaTopkPrefillKernelInput, SparseIndexerLogitsDecodeKernel,
    SparseIndexerLogitsDecodeKernelConfig, SparseIndexerLogitsDecodeKernelInput,
    SparseIndexerLogitsPrefillKernel, SparseIndexerLogitsPrefillKernelConfig,
    SparseIndexerLogitsPrefillKernelInput, SparseIndexerTopkKernel,
};
use kernel::{
    AttnPrefillLog, BuildError, CostNode, CostTreeBuilder, Evaluator, LeafMetrics, PerfApiBridge,
    Probe,
};

/// The top-k selection scores and indices, as the framework allocates them.
const LOGITS_DTYPE: DType = DType::Fp32;
const INDEX_DTYPE: &str = "int32";
/// Independent normal scores, like a live indexer's (see `sparse_indexer_topk`).
const TOPK_CONTEXT_MODE: &str = "uniform_random";
const PREFILL_SPAN: &str = "single_causal_tail";

#[derive(Clone, Debug)]
pub struct SparseGqaIndexerOpConfig {
    pub gpu_name: String,
    /// Indexer query heads; the indexer has one key head.
    pub num_heads: u32,
    pub head_dim: u32,
    /// Tokens pooled into one compressed key.
    pub compress_ratio: u32,
    /// Tokens selected per row (`indexer_budget`); `token_topk / compress_ratio`
    /// groups are kept.
    pub token_topk: u32,
    /// Query rows of every decode request (1 + draft tokens for a verify step).
    pub decode_query_len: u32,
    /// The deployment's `max_model_len` and KV page size: they set the padded
    /// decode logits row.
    pub max_model_len: u32,
    pub kv_block_size: u32,
    /// Compressed-key cache dtype; the queries and logits operands share it.
    pub cache_dtype: DType,
    pub logits_decode_backends: Vec<&'static str>,
    pub logits_prefill_backends: Vec<&'static str>,
    pub topk_decode_backends: Vec<&'static str>,
    pub topk_prefill_backends: Vec<&'static str>,
}

/// One step as the indexer sees it.
#[derive(Clone, Debug, Default)]
pub struct SparseGqaIndexerOpInput {
    /// Decode requests the decode launch covers (graph-padded under a FULL
    /// graph); each owns `decode_query_len` rows.
    pub decode_requests: u32,
    /// Context of each real decode request, its query rows included.
    pub decode_kv_lens: Vec<u32>,
    /// `(cached prefix, new tokens)` of each prefill chunk.
    pub prefill_chunks: Vec<(u32, u32)>,
}

#[derive(Clone, Debug)]
pub struct SparseGqaIndexerOpResolved {
    pub logits_decode: SparseIndexerLogitsDecodeKernelConfig,
    pub topk_decode: DsaPersistentTopkDecodeKernelConfig,
    pub logits_prefill: SparseIndexerLogitsPrefillKernelConfig,
    pub topk_prefill: DsaTopkPrefillKernelConfig,
    pub decode_query_len: u32,
    pub compress_ratio: u32,
    pub logits_width: u32,
}

/// The leaf inputs of one step; `None` is a launch that does not happen.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SparseGqaIndexerPlan {
    /// Requests and the mean of their complete groups.
    pub decode: Option<(u32, u32)>,
    pub prefill_chunks: Vec<(u32, u32)>,
    /// `(rows, keys of the last row)` of the chunk that stands for them all.
    pub prefill_topk: Option<(u32, u32)>,
}

pub struct SparseGqaIndexerOp {
    pub name: String,
    logits_decode: Arc<SparseIndexerLogitsDecodeKernel>,
    topk_decode: Arc<SparseIndexerTopkKernel>,
    logits_prefill: Arc<SparseIndexerLogitsPrefillKernel>,
    topk_prefill: Arc<DsaTopkPrefillKernel>,
    resolved: SparseGqaIndexerOpResolved,
}

impl SparseGqaIndexerOp {
    /// Expand the op config into its kernel configs. Pure.
    pub fn resolve_config(cfg: &SparseGqaIndexerOpConfig) -> SparseGqaIndexerOpResolved {
        assert!(cfg.compress_ratio > 0, "compress_ratio must be positive");
        assert_eq!(
            cfg.token_topk % cfg.compress_ratio,
            0,
            "token_topk {} must be whole groups of {}",
            cfg.token_topk,
            cfg.compress_ratio
        );
        assert_eq!(
            cfg.kv_block_size % cfg.compress_ratio,
            0,
            "KV page {} must hold whole groups of {}",
            cfg.kv_block_size,
            cfg.compress_ratio
        );
        assert!(
            cfg.decode_query_len > 0,
            "decode_query_len must be positive"
        );
        let gpu = &cfg.gpu_name;
        let logits_width =
            decode_logits_width(cfg.max_model_len, cfg.kv_block_size, cfg.compress_ratio);
        let block_topk = cfg.token_topk / cfg.compress_ratio;
        SparseGqaIndexerOpResolved {
            logits_decode: SparseIndexerLogitsDecodeKernelConfig {
                backends: cfg.logits_decode_backends.clone(),
                gpu_name: gpu.clone(),
                next_n: cfg.decode_query_len,
                num_heads: cfg.num_heads.into(),
                head_dim: cfg.head_dim.into(),
                dtype: cfg.cache_dtype,
            },
            topk_decode: DsaPersistentTopkDecodeKernelConfig {
                backends: cfg.topk_decode_backends.clone(),
                gpu_name: gpu.clone(),
                next_n: cfg.decode_query_len,
                max_model_len: logits_width.into(),
                top_k: block_topk,
                logits_row_stride: logits_width.into(),
                logits_dtype: LOGITS_DTYPE,
                index_dtype: INDEX_DTYPE.into(),
                context_mode: TOPK_CONTEXT_MODE.into(),
            },
            logits_prefill: SparseIndexerLogitsPrefillKernelConfig {
                backends: cfg.logits_prefill_backends.clone(),
                gpu_name: gpu.clone(),
                num_heads: cfg.num_heads.into(),
                head_dim: cfg.head_dim.into(),
                compress_ratio: cfg.compress_ratio,
                dtype: cfg.cache_dtype,
            },
            topk_prefill: DsaTopkPrefillKernelConfig {
                backends: cfg.topk_prefill_backends.clone(),
                gpu_name: gpu.clone(),
                num_sequences: 1,
                top_k: block_topk,
                logits_dtype: LOGITS_DTYPE,
                index_dtype: INDEX_DTYPE.into(),
                span_mode: PREFILL_SPAN.into(),
                queries_per_key: Some(cfg.compress_ratio),
            },
            decode_query_len: cfg.decode_query_len,
            compress_ratio: cfg.compress_ratio,
            logits_width,
        }
    }

    pub fn build(
        name: String,
        resolved: SparseGqaIndexerOpResolved,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        let r = resolved.clone();
        Ok(Self {
            logits_decode: Arc::new(SparseIndexerLogitsDecodeKernel::build(
                format!("{name}.logits_decode"),
                r.logits_decode,
                bridge,
            )?),
            topk_decode: Arc::new(SparseIndexerTopkKernel::build(
                format!("{name}.topk_decode"),
                r.topk_decode,
                bridge,
            )?),
            logits_prefill: Arc::new(SparseIndexerLogitsPrefillKernel::build(
                format!("{name}.logits_prefill"),
                r.logits_prefill,
                bridge,
            )?),
            topk_prefill: Arc::new(DsaTopkPrefillKernel::build(
                format!("{name}.topk_prefill"),
                r.topk_prefill,
                bridge,
            )?),
            name,
            resolved,
        })
    }

    pub fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        CostNode::Sum(vec![
            leaf(builder, &self.name, "logits_decode", &*self.logits_decode),
            leaf(builder, &self.name, "topk_decode", &*self.topk_decode),
            leaf(builder, &self.name, "logits_prefill", &*self.logits_prefill),
            leaf(builder, &self.name, "topk_prefill", &*self.topk_prefill),
        ])
    }

    pub fn eval(&self, input: &SparseGqaIndexerOpInput, ev: &mut Evaluator) {
        let r = &self.resolved;
        let plan = plan(r, input);
        let (mut logits, mut topk) = (LeafMetrics::ZERO, LeafMetrics::ZERO);
        if plan.decode.is_some() {
            logits = self.logits_decode.eval(&plan.logits_decode_input(r));
            topk = self.topk_decode.eval(&plan.topk_decode_input(r));
        }
        ev.push(logits, || plan.logits_decode_input(r).into());
        ev.push(topk, || plan.topk_decode_input(r).into());
        let logits = crate::sum_launches(&*self.logits_prefill, prefill_logits_inputs(&plan));
        ev.push(logits, || plan.prefill_log().into());
        let topk = match plan.prefill_topk {
            Some(_) => self.topk_prefill.eval(&plan.topk_prefill_input()),
            None => LeafMetrics::ZERO,
        };
        ev.push(topk, || plan.topk_prefill_input().into());
    }

    /// The launches of the slot that sums several calls.
    pub(crate) fn slot_launches(
        &self,
        plan: &SparseGqaIndexerPlan,
        slot: usize,
    ) -> Option<OpLaunches> {
        (slot == 2).then(|| OpLaunches::of(prefill_logits_inputs(plan)))
    }
}

/// The input of each slot, whether it launches or not.
impl SparseGqaIndexerPlan {
    pub(crate) fn logits_decode_input(
        &self,
        r: &SparseGqaIndexerOpResolved,
    ) -> SparseIndexerLogitsDecodeKernelInput {
        let (batch_size, num_keys) = self.decode.unwrap_or((0, 0));
        SparseIndexerLogitsDecodeKernelInput {
            batch_size,
            num_keys,
            logits_width: r.logits_width,
        }
    }

    pub(crate) fn topk_decode_input(
        &self,
        r: &SparseGqaIndexerOpResolved,
    ) -> DsaPersistentTopkDecodeKernelInput {
        let (batch_size, groups) = self.decode.unwrap_or((0, 0));
        DsaPersistentTopkDecodeKernelInput {
            batch_size,
            // The top-k rows need every row of a request non-negative.
            context_len: groups.max(r.decode_query_len - 1),
        }
    }

    pub(crate) fn prefill_log(&self) -> AttnPrefillLog {
        AttnPrefillLog {
            prefill_chunk_pairs: self.prefill_chunks.clone(),
        }
    }

    pub(crate) fn topk_prefill_input(&self) -> DsaTopkPrefillKernelInput {
        let (num_queries, num_keys) = self.prefill_topk.unwrap_or((0, 0));
        DsaTopkPrefillKernelInput {
            num_queries,
            num_keys,
        }
    }
}

fn prefill_logits_inputs(
    plan: &SparseGqaIndexerPlan,
) -> impl Iterator<Item = SparseIndexerLogitsPrefillKernelInput> + '_ {
    plan.prefill_chunks.iter().map(|&(prefix_len, num_queries)| {
        SparseIndexerLogitsPrefillKernelInput {
            num_queries,
            prefix_len,
        }
    })
}

fn leaf<K: Probe>(builder: &mut CostTreeBuilder, name: &str, slot: &str, kernel: &K) -> CostNode {
    builder.leaf(
        format!("{name}.{slot}"),
        kernel.kind(),
        kernel.describe_config(),
    )
}

/// Columns of the padded decode logits row: the page-table width times the
/// compressed keys one page holds.
pub fn decode_logits_width(max_model_len: u32, kv_block_size: u32, compress_ratio: u32) -> u32 {
    max_model_len.div_ceil(kv_block_size) * (kv_block_size / compress_ratio)
}

/// `Σ_{x=1..n} ⌊x / r⌋`: complete groups summed over rows whose context runs
/// 1 to `n`.
fn groups_prefix_sum(n: u64, r: u64) -> u64 {
    let (a, b) = (n / r, n % r);
    r * a * a.saturating_sub(1) / 2 + a * (b + 1)
}

/// Complete groups summed over rows whose context runs `lo..=hi`.
fn groups_sum(lo: u64, hi: u64, r: u64) -> u64 {
    if hi < lo {
        return 0;
    }
    groups_prefix_sum(hi, r) - groups_prefix_sum(lo.saturating_sub(1), r)
}

fn rounded_mean(sum: u64, count: u64) -> u32 {
    ((sum + count / 2) / count) as u32
}

/// `(rows, keys of the last row)` of one chunk with as many rows as all of
/// `chunks` and the same mean of keys per row, as far as a chunk that long can
/// have so few. One chunk stands for itself.
fn prefill_topk(chunks: &[(u32, u32)], compress_ratio: u32) -> Option<(u32, u32)> {
    let r = u64::from(compress_ratio);
    let (mut rows, mut keys) = (0u64, 0u64);
    for &(prefix, new) in chunks {
        let (prefix, new) = (u64::from(prefix), u64::from(new));
        rows += new;
        keys += groups_sum(prefix + 1, prefix + new, r);
    }
    let spread = u64::from(rounded_mean(groups_sum(1, rows, r), rows.max(1)));
    (rows > 0).then(|| {
        // Within a chunk of `rows` rows the last sees `rows / r` keys more than
        // the one before the first; the mean lies `rows / r - spread` below it.
        let last = u64::from(rounded_mean(keys, rows)) + rows / r - spread;
        (rows as u32, last.max(rows / r) as u32)
    })
}

/// Raw keys each request's ring keeps between steps: the open group plus every
/// speculative row, in whole groups (`common/qsa_cache.py`
/// `QSAKeyStateCache.get_kv_cache_spec`).
pub fn ring_tokens(compress_ratio: u32, num_speculative_tokens: u32) -> u32 {
    compress_ratio * (compress_ratio + num_speculative_tokens).div_ceil(compress_ratio)
}

/// Every leaf input of one step. Pure.
pub fn plan(r: &SparseGqaIndexerOpResolved, input: &SparseGqaIndexerOpInput) -> SparseGqaIndexerPlan {
    let real_decodes = input.decode_kv_lens.len() as u32;
    assert!(
        input.decode_requests >= real_decodes,
        "decode launch covers {} requests but {} are real",
        input.decode_requests,
        real_decodes
    );
    let decode = (input.decode_requests > 0).then(|| {
        let groups: u64 = input
            .decode_kv_lens
            .iter()
            .map(|&kv| u64::from(kv / r.compress_ratio))
            .sum();
        (
            input.decode_requests,
            rounded_mean(groups, u64::from(real_decodes.max(1))),
        )
    });
    let prefill_chunks: Vec<(u32, u32)> = input
        .prefill_chunks
        .iter()
        .copied()
        .filter(|&(_, new)| new > 0)
        .collect();
    SparseGqaIndexerPlan {
        decode,
        prefill_topk: prefill_topk(&prefill_chunks, r.compress_ratio),
        prefill_chunks,
    }
}

#[cfg(test)]
mod tests {
    use crate::compound::sparse_gqa_indexer::*;

    fn resolved() -> SparseGqaIndexerOpResolved {
        SparseGqaIndexerOp::resolve_config(&SparseGqaIndexerOpConfig {
            gpu_name: "NVIDIA B200".into(),
            num_heads: 4,
            head_dim: 128,
            compress_ratio: 4,
            token_topk: 2048,
            decode_query_len: 4,
            max_model_len: 131072,
            kv_block_size: 3200,
            cache_dtype: DType::Fp8E4m3,
            logits_decode_backends: vec!["vllm_triton"],
            logits_prefill_backends: vec!["vllm_triton"],
            topk_decode_backends: vec!["flashinfer_gvr2"],
            topk_prefill_backends: vec!["flashinfer_gvr2"],
        })
    }

    #[test]
    fn configs_key_the_profiled_rows() {
        let r = resolved();
        assert_eq!(r.logits_width, 32800);
        assert_eq!((r.topk_decode.next_n, r.topk_decode.top_k), (4, 512));
        assert_eq!(r.topk_decode.logits_row_stride.get(), 32800);
        assert_eq!(r.topk_decode.context_mode, "uniform_random");
        assert_eq!(r.topk_prefill.queries_per_key, Some(4));
        assert_eq!(r.logits_decode.next_n, 4);
    }

    #[test]
    fn group_sums_match_a_direct_count() {
        for r in [1u64, 4, 8] {
            for lo in 1..40u64 {
                for hi in lo..60 {
                    let direct: u64 = (lo..=hi).map(|x| x / r).sum();
                    assert_eq!(groups_sum(lo, hi, r), direct, "r {r} {lo}..={hi}");
                }
            }
        }
    }

    #[test]
    fn a_verify_step_runs_the_decode_half_at_the_mean_context() {
        let r = resolved();
        let p = plan(
            &r,
            &SparseGqaIndexerOpInput {
                decode_requests: 4,
                decode_kv_lens: vec![32768, 4096, 4096, 4096],
                prefill_chunks: vec![],
            },
        );
        assert_eq!(p.decode, Some((4, 2816)));
        assert_eq!(p.prefill_topk, None);
        assert_eq!(p.topk_decode_input(&r).context_len, 2816);
    }

    #[test]
    fn a_single_chunk_is_its_own_prefill_selection() {
        for (prefix, new) in [(0, 2048), (126976, 2048), (100, 25), (0, 1), (7, 4)] {
            let (rows, keys) = prefill_topk(&[(prefix, new)], 4).unwrap();
            assert_eq!(rows, new);
            assert!(keys.abs_diff((prefix + new) / 4) <= 1, "{prefix}+{new}: {keys}");
        }
    }

    #[test]
    fn several_chunks_keep_their_mean_keys_per_row() {
        let (rows, keys) = prefill_topk(&[(8192, 512), (16384, 512)], 4).unwrap();
        assert_eq!(rows, 1024);
        // Means 2112 and 4160; the last row of a 1024-row chunk is 128 above its mean.
        assert!(keys.abs_diff(3136 + 128) <= 1, "{keys}");
        let (rows, keys) = prefill_topk(&[(0, 100); 20], 4).unwrap();
        assert_eq!(rows, 2000);
        assert_eq!(keys, 500, "a chunk of 2000 rows completes 500 keys itself");
    }

    /// A mixed step runs both halves.
    #[test]
    fn mixed_step_runs_both_branches() {
        let p = plan(
            &resolved(),
            &SparseGqaIndexerOpInput {
                decode_requests: 128,
                decode_kv_lens: vec![4096; 128],
                prefill_chunks: vec![(0, 1536), (50, 0)],
            },
        );
        assert_eq!(p.decode, Some((128, 1024)));
        assert_eq!(p.prefill_chunks, [(0, 1536)]);
        assert_eq!(p.prefill_topk.unwrap().0, 1536);
    }
}
