//! vLLM's split of the prefill DSA indexer into launches, shared by the GLM-5.2
//! / 5.3 indexer op and the GLM-5.3-Flash program.
//!
//! vLLM scores a step's prefill rows into one dense fp32 `[rows, keys]` matrix
//! and bounds it by `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB`: requests are packed
//! into one MQA-logits + top-k launch pair while the matrix fits, and a request
//! that alone exceeds it runs in row slices. SGLang has its own rule (a share
//! of free memory, `mqa_logits_utils.py`) and does not use this module.
//!
//! This is the dense path, `VLLM_USE_FUSED_MQA_TOPK=0`. vLLM c5db9bd turns the
//! fused MQA + top-k kernel on by default; it is not modeled.

use std::sync::Arc;

use kernel::kernels::dsa_topk_prefill::takes_row_starts;
use kernel::kernels::{
    DsaMqaLogitsPrefillKernelInput, DsaTopkPrefillKernel, DsaTopkPrefillKernelConfig,
    DsaTopkPrefillKernelInput,
};
use kernel::slot_input::DsaIndexerPrefillLog;
use kernel::{BuildError, LeafMetrics, PerfApiBridge, Probe};

use crate::OpLaunches;

/// vLLM's default `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` (`vllm/envs.py`).
pub const VLLM_INDEXER_MAX_LOGITS_MB: u32 = 512;

/// vLLM `get_max_prefill_buffer_size`: the gathered index-K workspace holds
/// `40 * max_model_len` keys, and a request pack never exceeds it.
const PREFILL_KEY_WORKSPACE_PER_MODEL_LEN: u64 = 40;

const LOGITS_BYTES: u64 = 4;

/// What bounds one prefill indexer launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VllmPrefillBudget {
    /// Context tokens per index key (1: every token is a key).
    pub index_kpool: u32,
    /// fp32 logits elements one call may hold.
    pub max_logits_elems: u64,
    /// Keys one request pack may gather.
    pub max_keys: u64,
}

impl VllmPrefillBudget {
    pub fn new(index_kpool: u32, max_logits_bytes: u64, max_model_len: u32) -> Self {
        Self {
            index_kpool,
            max_logits_elems: max_logits_bytes / LOGITS_BYTES,
            max_keys: PREFILL_KEY_WORKSPACE_PER_MODEL_LEN * u64::from(max_model_len),
        }
    }
}

/// One MQA-logits call and the top-k over its rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillChunk {
    pub rows: u32,
    /// The key count of the causal tail (`index_kpool` rows per key) that holds
    /// as many (row, key) pairs as the chunk, where the row at position `pos`
    /// spans `(pos + 1) / index_kpool` keys. For one request ending on a key
    /// boundary this is its key count. Never below `rows / index_kpool`, the
    /// kernel's span contract; a pack of several fresh requests can hit that
    /// floor.
    pub keys: u32,
    /// Columns of the logits matrix: the keys of every request in the pack. No row
    /// of a pack of several sees them all.
    pub matrix_keys: u32,
    /// Keys gathered ahead of this launch: the whole pack's before its first
    /// slice, 0 before the later ones (vLLM `skip_kv_gather`).
    pub gathered_keys: u32,
    /// Every row starts at key 0: one request, or a query slice of one. A
    /// pack of several requests offsets each later request's rows.
    pub single_request: bool,
}

/// vLLM's `_split_indexer_prefill_chunks` (`v1/attention/backends/mla/
/// indexer.py`) over `(prefix, append)` requests: pack requests in order while
/// the pack's `rows x keys` stays within the logits budget and its keys within
/// the workspace; a request that alone exceeds the budget is split along its
/// queries into `max_logits_elems / keys`-row slices. Keys are
/// `context / index_kpool` per request; a pack with none is skipped.
pub fn plan_prefill_chunks(
    pairs: &[(u32, u32)],
    budget: &VllmPrefillBudget,
) -> Result<Vec<PrefillChunk>, String> {
    let kpool = budget.index_kpool;
    let context_keys = |&(prefix, append): &(u32, u32)| u64::from((prefix + append) / kpool);
    let mut chunks = Vec::new();
    let mut end = 0;
    while end < pairs.len() {
        let start = end;
        let (mut rows, mut keys) = (0_u64, 0_u64);
        while end < pairs.len() {
            let new_rows = rows + u64::from(pairs[end].1);
            let new_keys = keys + context_keys(&pairs[end]);
            if new_keys > budget.max_keys || new_rows * new_keys > budget.max_logits_elems {
                break;
            }
            (rows, keys) = (new_rows, new_keys);
            end += 1;
        }
        if end == start {
            (rows, keys) = (u64::from(pairs[end].1), context_keys(&pairs[end]));
            end += 1;
        }
        if keys == 0 {
            continue;
        }
        let pack = &pairs[start..end];
        let slice_rows = (budget.max_logits_elems / keys).max(1);
        let mut offset = 0;
        while offset < rows {
            let slice = slice_rows.min(rows - offset);
            let gathered = if offset == 0 { keys } else { 0 };
            chunks.push(chunk(pack, offset, slice, keys, gathered, kpool)?);
            offset += slice;
        }
    }
    Ok(chunks)
}

/// The chunk over rows `[offset, offset + slice)` of a pack's concatenated
/// queries.
fn chunk(
    pack: &[(u32, u32)],
    offset: u64,
    slice: u64,
    matrix_keys: u64,
    gathered: u64,
    kpool: u32,
) -> Result<PrefillChunk, String> {
    let mut row_keys = 0_u64;
    let mut first_row = 0_u64;
    for &(prefix, append) in pack {
        let lo = offset.max(first_row);
        let hi = (offset + slice).min(first_row + u64::from(append));
        if lo < hi {
            // Rows of this request at positions prefix + (lo..hi) - first_row.
            let from = u64::from(prefix) + lo - first_row;
            let to = u64::from(prefix) + hi - first_row;
            row_keys += key_prefix_sum(to as u32, kpool) - key_prefix_sum(from as u32, kpool);
        }
        first_row += u64::from(append);
    }
    // The row `i` from the end sees ceil(i / kpool) fewer keys, so
    // rows * keys - sum of ceil(i / kpool) == row_keys, solved for keys.
    let missing = key_prefix_sum(slice as u32 + kpool - 2, kpool);
    let keys = (row_keys + missing).div_ceil(slice);
    let floor = (slice / u64::from(kpool)).max(1);
    let narrow = |value: u64, what: &str| {
        u32::try_from(value).map_err(|_| format!("prefill indexer {what} overflow u32"))
    };
    Ok(PrefillChunk {
        rows: narrow(slice, "rows")?,
        keys: narrow(keys.max(floor), "keys")?,
        matrix_keys: narrow(matrix_keys, "matrix keys")?,
        gathered_keys: narrow(gathered, "gathered keys")?,
        single_request: pack.len() == 1,
    })
}

/// `sum over x in 1..=n of x / kpool`: the keys spanned by the rows at
/// positions `0..n`.
pub fn key_prefix_sum(n: u32, kpool: u32) -> u64 {
    let (n, kpool) = (u64::from(n), u64::from(kpool));
    let (q, r) = (n / kpool, n % kpool);
    kpool * q * q.saturating_sub(1) / 2 + q * (r + 1)
}

/// The top-k candidates for packs of several requests: `topk`'s backends that
/// take row starts, `None` when all of them do. Reads the backends as built,
/// after any run-config override.
pub fn build_packed_topk(
    topk: &DsaTopkPrefillKernel,
    name: &str,
    bridge: &PerfApiBridge,
) -> Result<Option<Arc<DsaTopkPrefillKernel>>, BuildError> {
    let backends = topk.config.backends.clone();
    let packed: Vec<&'static str> = backends
        .iter()
        .copied()
        .filter(|&backend| takes_row_starts(backend))
        .collect();
    if packed.is_empty() {
        return Err(BuildError::NoBackendForLaunch {
            kind: "dsa_topk_prefill",
            role: name.to_string(),
            backends,
            launch: "a launch packing several requests (row starts)",
        });
    }
    if packed.len() == backends.len() {
        return Ok(None);
    }
    DsaTopkPrefillKernel::build(
        format!("{name}.packed"),
        DsaTopkPrefillKernelConfig {
            backends: packed,
            ..topk.config.clone()
        },
        bridge,
    )
    .map(|kernel| Some(Arc::new(kernel)))
}

/// The (query, key) of every launch.
pub(crate) fn prefill_launch_log(chunks: &[PrefillChunk]) -> DsaIndexerPrefillLog {
    DsaIndexerPrefillLog {
        prefill_query_key_pairs: chunks.iter().map(|chunk| (chunk.rows, chunk.keys)).collect(),
    }
}

pub(crate) fn logits_input(chunk: &PrefillChunk) -> DsaMqaLogitsPrefillKernelInput {
    DsaMqaLogitsPrefillKernelInput {
        num_queries: chunk.rows,
        num_keys: chunk.keys,
    }
}

pub(crate) fn topk_input(chunk: &PrefillChunk) -> DsaTopkPrefillKernelInput {
    DsaTopkPrefillKernelInput {
        num_queries: chunk.rows,
        num_keys: chunk.keys,
    }
}

/// The kernel a chunk's top-k runs on when it is not the slot's own.
fn packed_for<'a>(
    packed: Option<&'a DsaTopkPrefillKernel>,
    chunk: &PrefillChunk,
) -> Option<&'a DsaTopkPrefillKernel> {
    packed.filter(|_| !chunk.single_request)
}

/// The launches [`eval_chunk_topk`] prices.
pub(crate) fn topk_launches(
    packed: Option<&DsaTopkPrefillKernel>,
    chunks: &[PrefillChunk],
) -> OpLaunches {
    OpLaunches::on_kernels(chunks.iter().map(|chunk| {
        let own_config = packed_for(packed, chunk).map(Probe::describe_config);
        (topk_input(chunk).into(), own_config)
    }))
}

/// One chunk's top-k: on `packed` when the chunk needs row starts and not all
/// of `topk`'s backends take them.
pub fn eval_chunk_topk(
    topk: &DsaTopkPrefillKernel,
    packed: Option<&DsaTopkPrefillKernel>,
    chunk: &PrefillChunk,
) -> LeafMetrics {
    let input = topk_input(chunk);
    let Some(packed) = packed_for(packed, chunk) else {
        return topk.eval(&input);
    };
    let mut metrics = packed.eval(&input);
    // Report the pick against the slot's own backend list.
    let picked = packed.config.backends.get(usize::from(metrics.backend_index));
    metrics.backend_index = topk
        .config
        .backends
        .iter()
        .position(|backend| Some(backend) == picked)
        .map_or(LeafMetrics::NO_BACKEND, |index| index as u8);
    metrics
}

#[cfg(test)]
mod tests {
    use crate::compound::vllm_prefill_chunks::*;
    use kernel::bridge::DType;
    use kernel::CoverageFlags;

    fn plan(pairs: &[(u32, u32)], max_model_len: u32) -> Vec<PrefillChunk> {
        let bytes = u64::from(VLLM_INDEXER_MAX_LOGITS_MB) << 20;
        plan_prefill_chunks(pairs, &VllmPrefillBudget::new(1, bytes, max_model_len)).unwrap()
    }

    fn shape(chunks: &[PrefillChunk]) -> Vec<(u32, u32, bool)> {
        chunks
            .iter()
            .map(|c| (c.rows, c.gathered_keys, c.single_request))
            .collect()
    }

    /// Catches a different packing than vLLM's. The expected launches are what
    /// `_split_indexer_prefill_chunks` of vLLM c5db9bd returns for the same
    /// requests with `fused_mqa_topk_eligible=False`.
    #[test]
    fn requests_of_mixed_lengths_pack_and_split_as_vllm_does() {
        let chunks = plan(
            &[
                (3_000, 1_000),
                (20_000, 2_000),
                (60_000, 1_500),
                (500, 300),
                (260_000, 4_000),
                (7_000, 1_000),
            ],
            1 << 20,
        );
        let mut expected = vec![(3_000, 26_000, false), (1_800, 62_300, false)];
        // 2^27 / 264,000 = 508 rows per slice; the keys are gathered once.
        expected.push((508, 264_000, true));
        expected.extend([(508, 0, true); 6]);
        expected.push((4_000 - 7 * 508, 0, true));
        expected.push((1_000, 8_000, true));
        assert_eq!(shape(&chunks), expected);
        // The workspace holds 40 * max_model_len keys.
        assert_eq!(
            shape(&plan(&[(8_000, 10); 50], 8_192)),
            vec![(400, 40 * 8_010, false), (100, 10 * 8_010, false)]
        );
    }

    /// Catches an off-by-one at the budget: a matrix of exactly 2^27 elements
    /// is one launch, one key more is two.
    #[test]
    fn the_budget_is_inclusive() {
        let one = plan(&[(65_536 - 2_048, 2_048)], 1 << 20);
        assert_eq!(shape(&one), vec![(2_048, 65_536, true)]);
        assert_eq!(one[0].keys, 65_536);
        let two = plan(&[(65_537 - 2_048, 2_048)], 1 << 20);
        assert_eq!(shape(&two), vec![(2_047, 65_537, true), (1, 0, true)]);
        let packed = plan(&[(31_744, 1_024); 2], 1 << 20);
        assert_eq!(shape(&packed), vec![(2_048, 65_536, false)]);
        let apart = plan(&[(31_744, 1_024), (31_745, 1_024)], 1 << 20);
        assert_eq!(
            shape(&apart),
            vec![(1_024, 32_768, true), (1_024, 32_769, true)]
        );
    }

    /// Catches the full-context GLM-5.3 chunk going back to one launch that no
    /// profile covers, or a slice priced past the last key its rows see.
    #[test]
    fn a_32k_row_chunk_at_265k_context_runs_in_65_slices() {
        let chunks = plan(&[(265_079 - 32_768, 32_768)], 1 << 20);
        assert_eq!(chunks.len(), 65);
        assert!(chunks[..64].iter().all(|c| c.rows == 506));
        assert_eq!(chunks[64].rows, 384);
        let mut position = 265_079 - 32_768;
        for chunk in &chunks {
            position += chunk.rows;
            assert_eq!(chunk.keys, position);
        }
        assert_eq!(position, 265_079);
    }

    /// A pack no backend covers must reach the caller as the miss it is, for the
    /// run's error to name the kernel, not end in an index out of bounds.
    #[test]
    fn an_uncovered_pack_is_a_miss() {
        let bridge = PerfApiBridge::structure_only().answering_misses();
        let config = DsaTopkPrefillKernelConfig {
            backends: vec!["deep_select", "cuda_row_scan"],
            gpu_name: "NVIDIA B200".into(),
            num_sequences: 1,
            top_k: 512,
            logits_dtype: DType::Fp32,
            index_dtype: "int32".into(),
            span_mode: "single_causal_tail".into(),
            queries_per_key: Some(4),
        };
        let topk = DsaTopkPrefillKernel::build("topk".into(), config, &bridge).unwrap();
        let packed = build_packed_topk(&topk, "topk", &bridge).unwrap();
        assert!(packed.is_some());
        let chunks = plan(&[(1_000, 100); 2], 8_192);
        assert!(!chunks[0].single_request);
        let metrics = eval_chunk_topk(&topk, packed.as_deref(), &chunks[0]);
        assert!(metrics.coverage.contains(CoverageFlags::NO_COVERAGE));
        assert_eq!(metrics.backend_index, LeafMetrics::NO_BACKEND);
    }

    #[test]
    fn key_prefix_sum_counts_completed_pools() {
        for kpool in [1, 4] {
            let brute = |n: u32| (1..=n).map(|x| u64::from(x / kpool)).sum::<u64>();
            for n in [0, 1, 3, 4, 5, 7, 8, 9, 2047, 2048, 2049] {
                assert_eq!(key_prefix_sum(n, kpool), brute(n), "n = {n}");
            }
        }
    }
}
