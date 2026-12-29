//! DeepSeek-V4.1 sparse-indexer scoring: logits, top-k and candidate masks.
//!
//! This is the eager `indexer_op` of an index-source layer (fork
//! `model_executor/layers/sparse_attn_indexer.py:726` logits, `:770` top-k),
//! everything after the indexer Q/K preparation. The preparation GEMMs and
//! stores run on the attention block's stream fan-out, so they stay there.
//!
//! Leaves, in launch order:
//!
//! 1. `prefill_k_gather` (placeholder): `cp_gather_indexer_k_quant_cache`
//!    gathers each prefill request's compressed index keys (128 FP8 bytes plus
//!    one fp32 scale per key) into a contiguous buffer.
//! 2. `prefill_logits`: DeepGEMM `sm100_mqa_logits`, reusing
//!    `dsa_mqa_logits_prefill` (B200 rows exist at 32 heads x 128, FP8,
//!    `single_causal_tail`). One `num_sequences = 1` call per request, summed;
//!    a request whose logits pass vLLM's 512 MiB budget runs as query
//!    sub-chunks, one call each (see [`INDEXER_MAX_LOGITS_ELEMS`]).
//! 3. `prefill_topk`: `topKPerRowPrefill` (top-512) over the logits of each
//!    call of (2), priced from `dsa_topk_prefill`.
//! 4. `decode_logits`: DeepGEMM `sm100_paged_mqa_logits`, reusing
//!    `dsa_paged_mqa_logits_decode` at `page_block_size = 128 / ratio`.
//! 5. `candidates` (candidate layers only): the writer selects each row's best
//!    key blocks (`select_candidate_blocks`, priced from `candidate_block_topk`)
//!    and the consumers mask their logits to them (`apply_candidate_mask`,
//!    `candidate_block_mask`). One call for the decode rows and one per prefill
//!    logits matrix; both land in this slot.
//! 6. `decode_topk`: `cooperative_topk_cs*<512>` up to 64 rows, the persistent
//!    top-k past them (fork `model_executor/layers/indexer_topk.py`), priced
//!    from `sparse_indexer_topk`.
//!
//! The candidate calls' prefill matrices are the ones vLLM builds, which pack
//! several requests ([`plan_prefill_chunks`]); (2) and (3) still price one call
//! per request. A call on DeepSelect follows the keys the rows hold rather than
//! the matrix, so a pack of several long requests is priced high there: 1.4 to
//! 7 times on the packs measured, 60 to 360 us per call.

use std::sync::Arc;

use crate::compound::vllm_prefill_chunks::{plan_prefill_chunks, VllmPrefillBudget, VLLM_INDEXER_MAX_LOGITS_MB};
use crate::elementwise::byte_rate_placeholder_shape;
use crate::CandidateBlocks;

use kernel::bridge::DType;
use kernel::kernels::{
    CandidateBlockKernelConfig, CandidateBlockKernelInput, CandidateBlockMaskKernel, CandidateBlockTopkKernel, CandidateRows,
    DsaMqaLogitsPrefillKernel, DsaMqaLogitsPrefillKernelConfig, DsaMqaLogitsPrefillKernelInput,
    DsaPagedMqaLogitsDecodeKernel, DsaPagedMqaLogitsDecodeKernelConfig,
    DsaPagedMqaLogitsDecodeKernelInput, DsaPersistentTopkDecodeKernelConfig,
    DsaPersistentTopkDecodeKernelInput, DsaTopkPrefillKernel, DsaTopkPrefillKernelConfig,
    DsaTopkPrefillKernelInput, ElementwiseKernel, ElementwiseKernelConfig, ElementwiseKernelInput,
    SparseIndexerTopkKernel, COOPERATIVE_BACKEND, COOPERATIVE_MAX_ROWS,
};
use kernel::{
    BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, LeafMetrics,
    PerfApiBridge, Probe, SlotInput,
};

/// One index-cache key: 128 FP8 bytes plus one fp32 scale.
const INDEX_KEY_BYTES: u32 = 132;
/// fp32 logits one prefill logits call may hold: vLLM's
/// `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` default 512 (fork `envs.py:61`).
/// `_split_indexer_prefill_chunks` (fork `v1/attention/backends/mla/
/// indexer.py:1208`) sub-chunks a request whose `queries x keys` exceeds it on
/// the query axis, `elems / keys` queries per call; the keys are gathered
/// once (`skip_kv_gather` for every later sub-chunk). A 2048-token chunk
/// splits past 65536 compressed keys.
const INDEXER_MAX_LOGITS_ELEMS: u32 = (VLLM_INDEXER_MAX_LOGITS_MB << 20) / 4;

/// Row stride of the measured decode top-k. With random scores it only spaces
/// the rows, so it is not the deployment's logits width (`sparse_indexer_topk`).
const TOPK_ROW_STRIDE: u32 = 65536;

/// Where a layer sits in the layer-20 candidate-block scheme.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CandidateRole {
    None,
    /// Layer 20: scores blocks and stores the top candidate blocks.
    Writer,
    /// Layers 24/28/32/36: mask their logits with layer 20's candidates.
    Consumer,
}

#[derive(Clone, Debug)]
pub struct PagedTokenIndexerOpConfig {
    pub gpu_name: String,
    /// The index source's compress ratio (1 or 2).
    pub compress_ratio: u32,
    /// Index heads per rank (the indexer is replicated: 32).
    pub num_heads: Dim,
    pub head_dim: Dim,
    pub index_topk: u32,
    /// Compressed keys per index-cache page: `kv_block_size / ratio`.
    pub page_block_size: u32,
    /// The model's `max_model_len`; the indexer sees `max_model_len / ratio`.
    pub max_model_len: u32,
    pub candidate: CandidateRole,
    pub candidate_blocks: CandidateBlocks,
    pub logits_prefill_backends: Vec<&'static str>,
    pub logits_decode_backends: Vec<&'static str>,
    pub topk_prefill_backends: Vec<&'static str>,
    /// The top-k of a decode call past [`COOPERATIVE_MAX_ROWS`] rows.
    pub topk_decode_backends: Vec<&'static str>,
    pub elementwise_backends: Vec<&'static str>,
    /// The writer's block selection.
    pub candidate_topk_backends: Vec<&'static str>,
    /// The consumers' mask.
    pub candidate_mask_backends: Vec<&'static str>,
}

#[derive(Clone, Debug, Default)]
pub struct PagedTokenIndexerOpInput {
    /// `(query_len, context_len)` per prefill request.
    pub prefill_query_context_pairs: Vec<(u32, u32)>,
    /// Resident KV length before each one-token decode row.
    pub decode_kv_lens: Vec<u32>,
}

#[derive(Clone, Debug)]
pub struct PagedTokenIndexerOpResolved {
    pub prefill_k_gather: ElementwiseKernelConfig,
    pub prefill_logits: DsaMqaLogitsPrefillKernelConfig,
    pub prefill_topk: DsaTopkPrefillKernelConfig,
    pub decode_logits: DsaPagedMqaLogitsDecodeKernelConfig,
    pub candidates: Option<CandidateConfig>,
    pub decode_topk: DsaPersistentTopkDecodeKernelConfig,
    pub compress_ratio: u32,
    pub max_model_len: u32,
}

/// The decode call of a candidate layer; its prefill calls differ only in `rows`.
#[derive(Clone, Debug)]
pub enum CandidateConfig {
    Select(CandidateBlockKernelConfig),
    Mask(CandidateBlockKernelConfig),
}

/// One candidate callable on decode rows and on prefill matrices. Both have the
/// same candidate backends, so a backend index means the same in either.
pub enum CandidateKernels {
    Select { decode: Arc<CandidateBlockTopkKernel>, prefill: Arc<CandidateBlockTopkKernel> },
    Mask { decode: Arc<CandidateBlockMaskKernel>, prefill: Arc<CandidateBlockMaskKernel> },
}

impl CandidateKernels {
    fn build(name: String, config: CandidateConfig, bridge: &PerfApiBridge) -> Result<Self, BuildError> {
        let prefill_name = format!("{name}.prefill");
        let prefill = |config: &CandidateBlockKernelConfig| CandidateBlockKernelConfig { rows: CandidateRows::Prefill, ..config.clone() };
        Ok(match config {
            CandidateConfig::Select(config) => CandidateKernels::Select {
                prefill: Arc::new(CandidateBlockTopkKernel::build(prefill_name, prefill(&config), bridge)?),
                decode: Arc::new(CandidateBlockTopkKernel::build(name, config, bridge)?),
            },
            CandidateConfig::Mask(config) => CandidateKernels::Mask {
                prefill: Arc::new(CandidateBlockMaskKernel::build(prefill_name, prefill(&config), bridge)?),
                decode: Arc::new(CandidateBlockMaskKernel::build(name, config, bridge)?),
            },
        })
    }

    fn leaf(&self, builder: &mut CostTreeBuilder, name: &str) -> CostNode {
        match self {
            CandidateKernels::Select { decode, .. } => leaf(builder, name, "candidates", &**decode),
            CandidateKernels::Mask { decode, .. } => leaf(builder, name, "candidates", &**decode),
        }
    }

    fn eval(&self, work: &CandidateWork) -> LeafMetrics {
        fn sum<K: Probe<Input = CandidateBlockKernelInput>>(decode: &K, prefill: &K, work: &CandidateWork) -> LeafMetrics {
            let mut metrics = LeafMetrics::ZERO;
            for call in &work.prefill {
                metrics.add_fanin(prefill.eval(call));
            }
            if let Some(call) = &work.decode {
                metrics.add_fanin(decode.eval(call));
            }
            metrics
        }
        match self {
            CandidateKernels::Select { decode, prefill } => sum(&**decode, &**prefill, work),
            CandidateKernels::Mask { decode, prefill } => sum(&**decode, &**prefill, work),
        }
    }

    /// The config of the prefill calls, which is not the slot's.
    pub(crate) fn prefill_config(&self) -> serde_json::Value {
        match self {
            CandidateKernels::Select { prefill, .. } => prefill.describe_config(),
            CandidateKernels::Mask { prefill, .. } => prefill.describe_config(),
        }
    }
}

pub struct PagedTokenIndexerOp {
    pub name: String,
    pub prefill_k_gather: Arc<ElementwiseKernel>,
    pub prefill_logits: Arc<DsaMqaLogitsPrefillKernel>,
    pub prefill_topk: Arc<DsaTopkPrefillKernel>,
    pub decode_logits: Arc<DsaPagedMqaLogitsDecodeKernel>,
    pub candidates: Option<CandidateKernels>,
    /// The persistent top-k; the slot's kernel.
    pub decode_topk: Arc<SparseIndexerTopkKernel>,
    /// Runs instead of it up to [`COOPERATIVE_MAX_ROWS`] rows, into the same slot.
    pub decode_topk_cooperative: Arc<SparseIndexerTopkKernel>,
    compress_ratio: u32,
    max_model_len: u32,
}

impl PagedTokenIndexerOp {
    /// Pure config expansion into the six sub-kernel configs.
    pub fn resolve(cfg: &PagedTokenIndexerOpConfig) -> PagedTokenIndexerOpResolved {
        assert!(
            matches!(cfg.compress_ratio, 1 | 2),
            "V4.1 index sources are ratio 1 or 2, got {}",
            cfg.compress_ratio
        );
        assert!(
            matches!(cfg.page_block_size, 64 | 128),
            "index page block must be 64 or 128, got {}",
            cfg.page_block_size
        );
        let elementwise = |input: u32, output: u32| {
            let (input, output) = byte_rate_placeholder_shape(input, output);
            ElementwiseKernelConfig {
                backends: cfg.elementwise_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                input_bytes_per_token: input.into(),
                output_bytes_per_token: output.into(),
            }
        };
        let candidate_config = |backends: &Vec<&'static str>| CandidateBlockKernelConfig {
            backends: backends.clone(),
            gpu_name: cfg.gpu_name.clone(),
            block_size: cfg.candidate_blocks.block_size,
            candidate_blocks: cfg.candidate_blocks.topk_blocks,
            logits_dtype: DType::Fp32,
            rows: CandidateRows::Decode { row_width: cfg.max_model_len / cfg.compress_ratio },
        };
        PagedTokenIndexerOpResolved {
            prefill_k_gather: elementwise(INDEX_KEY_BYTES, INDEX_KEY_BYTES),
            prefill_logits: DsaMqaLogitsPrefillKernelConfig {
                backends: cfg.logits_prefill_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                num_sequences: 1,
                num_heads: cfg.num_heads.clone(),
                head_dim: cfg.head_dim.clone(),
                q_dtype: DType::Fp8E4m3,
                k_dtype: DType::Fp8E4m3,
                k_scale_dtype: DType::Fp32,
                weight_dtype: DType::Fp32,
                output_dtype: DType::Fp32,
                span_mode: "single_causal_tail".to_string(),
                clean_logits: false,
                queries_per_key: None,
            },
            prefill_topk: DsaTopkPrefillKernelConfig {
                backends: cfg.topk_prefill_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                num_sequences: 1,
                top_k: cfg.index_topk,
                logits_dtype: DType::Fp32,
                index_dtype: "int32".to_string(),
                span_mode: "single_causal_tail".to_string(),
                queries_per_key: None,
            },
            decode_logits: DsaPagedMqaLogitsDecodeKernelConfig {
                backends: cfg.logits_decode_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                next_n: 1,
                max_model_len: (cfg.max_model_len / cfg.compress_ratio).into(),
                num_heads: cfg.num_heads.clone(),
                head_dim: cfg.head_dim.clone(),
                block_size: cfg.page_block_size,
                q_dtype: DType::Fp8E4m3,
                cache_dtype: DType::Fp8E4m3,
                scale_dtype: DType::Fp32,
                weight_dtype: DType::Fp32,
                output_dtype: DType::Fp32,
                context_mode: "uniform".to_string(),
                page_mapping: "unique_scattered".to_string(),
                cache_format: "page_planar_fp8_fp32_scale".to_string(),
                clean_logits: false,
            },
            candidates: match cfg.candidate {
                CandidateRole::None => None,
                CandidateRole::Writer => Some(CandidateConfig::Select(candidate_config(&cfg.candidate_topk_backends))),
                CandidateRole::Consumer => Some(CandidateConfig::Mask(candidate_config(&cfg.candidate_mask_backends))),
            },
            decode_topk: DsaPersistentTopkDecodeKernelConfig {
                backends: cfg.topk_decode_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                next_n: 1,
                max_model_len: TOPK_ROW_STRIDE.into(),
                top_k: cfg.index_topk,
                logits_row_stride: TOPK_ROW_STRIDE.into(),
                logits_dtype: DType::Fp32,
                index_dtype: "int32".to_string(),
                context_mode: "uniform_random".to_string(),
            },
            compress_ratio: cfg.compress_ratio,
            max_model_len: cfg.max_model_len,
        }
    }

    pub fn build(
        name: String,
        resolved: PagedTokenIndexerOpResolved,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        let slot = |suffix: &str| format!("{name}.{suffix}");
        Ok(Self {
            prefill_k_gather: Arc::new(ElementwiseKernel::build(
                slot("prefill_k_gather"),
                resolved.prefill_k_gather,
                bridge,
            )?),
            prefill_logits: Arc::new(DsaMqaLogitsPrefillKernel::build(
                slot("prefill_logits"),
                resolved.prefill_logits,
                bridge,
            )?),
            prefill_topk: Arc::new(DsaTopkPrefillKernel::build(
                slot("prefill_topk"),
                resolved.prefill_topk,
                bridge,
            )?),
            decode_logits: Arc::new(DsaPagedMqaLogitsDecodeKernel::build(
                slot("decode_logits"),
                resolved.decode_logits,
                bridge,
            )?),
            candidates: resolved
                .candidates
                .map(|config| CandidateKernels::build(slot("candidates"), config, bridge))
                .transpose()?,
            decode_topk_cooperative: Arc::new(SparseIndexerTopkKernel::build(
                slot("decode_topk.cooperative"),
                DsaPersistentTopkDecodeKernelConfig {
                    backends: vec![COOPERATIVE_BACKEND],
                    ..resolved.decode_topk.clone()
                },
                bridge,
            )?),
            decode_topk: Arc::new(SparseIndexerTopkKernel::build(
                slot("decode_topk"),
                resolved.decode_topk,
                bridge,
            )?),
            compress_ratio: resolved.compress_ratio,
            max_model_len: resolved.max_model_len,
            name,
        })
    }

    pub fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        let mut leaves = vec![
            leaf(builder, &self.name, "prefill_k_gather", &*self.prefill_k_gather),
            leaf(builder, &self.name, "prefill_logits", &*self.prefill_logits),
            leaf(builder, &self.name, "prefill_topk", &*self.prefill_topk),
            leaf(builder, &self.name, "decode_logits", &*self.decode_logits),
        ];
        if let Some(candidates) = &self.candidates {
            leaves.push(candidates.leaf(builder, &self.name));
        }
        leaves.push(leaf(builder, &self.name, "decode_topk", &*self.decode_topk));
        CostNode::Sum(leaves)
    }

    pub(crate) fn work(&self, input: &PagedTokenIndexerOpInput) -> IndexerWork {
        derive_work(input, self.compress_ratio, self.max_model_len)
    }

    pub fn eval(&self, input: &PagedTokenIndexerOpInput, ev: &mut Evaluator) {
        let work = self.work(input);

        push(&self.prefill_k_gather, work.prefill_k_gather, ev);

        let mut prefill_logits = LeafMetrics::ZERO;
        for shape in &work.prefill_logits {
            prefill_logits.add_fanin(self.prefill_logits.eval(shape));
        }
        let logged = work.prefill_logits.first().cloned().unwrap_or(
            DsaMqaLogitsPrefillKernelInput {
                num_queries: 0,
                num_keys: 0,
            },
        );
        ev.push(prefill_logits, || logged.into());

        let mut prefill_topk = LeafMetrics::ZERO;
        for shape in &work.prefill_topk {
            prefill_topk.add_fanin(self.prefill_topk.eval(shape));
        }
        let logged = work.prefill_topk.first().cloned().unwrap_or(DsaTopkPrefillKernelInput {
            num_queries: 0,
            num_keys: 0,
        });
        ev.push(prefill_topk, || logged.into());

        let decode_logits = match &work.decode_logits {
            Some(shape) => self.decode_logits.eval(shape),
            None => LeafMetrics::ZERO,
        };
        let logged = work
            .decode_logits
            .clone()
            .unwrap_or(DsaPagedMqaLogitsDecodeKernelInput {
                batch_size: 0,
                context_len: 0,
            });
        ev.push(decode_logits, || logged.into());

        if let Some(candidates) = &self.candidates {
            let logged = work.candidates.decode.or(work.candidates.prefill.first().copied());
            ev.push(candidates.eval(&work.candidates), || logged.unwrap_or(CandidateBlockKernelInput { num_queries: 0, context_len: 0 }).into());
        }
        let decode_topk = match &work.decode_topk {
            Some(shape) if runs_cooperative(shape) => LeafMetrics {
                // The chosen backend is not in this slot's candidate list.
                backend_index: LeafMetrics::NO_BACKEND,
                ..self.decode_topk_cooperative.eval(shape)
            },
            Some(shape) => self.decode_topk.eval(shape),
            None => LeafMetrics::ZERO,
        };
        let logged = work.decode_topk.clone().unwrap_or(DsaPersistentTopkDecodeKernelInput {
            batch_size: 0,
            context_len: 0,
        });
        ev.push(decode_topk, || logged.into());
    }
}

/// Whether vLLM selects this decode call's top-k with the cooperative kernel.
pub(crate) fn runs_cooperative(input: &DsaPersistentTopkDecodeKernelInput) -> bool {
    input.batch_size <= COOPERATIVE_MAX_ROWS
}

fn leaf<K: Probe>(builder: &mut CostTreeBuilder, name: &str, suffix: &str, kernel: &K) -> CostNode {
    builder.leaf(
        format!("{name}.{suffix}"),
        kernel.kind(),
        kernel.describe_config(),
    )
}

fn push(kernel: &ElementwiseKernel, input: ElementwiseKernelInput, ev: &mut Evaluator) {
    let metrics = if input.num_tokens == 0 {
        LeafMetrics::ZERO
    } else {
        kernel.eval(&input)
    };
    ev.push(metrics, || SlotInput::from(input));
}

/// Per-call shapes of the six leaves.
pub(crate) struct IndexerWork {
    pub prefill_k_gather: ElementwiseKernelInput,
    pub prefill_logits: Vec<DsaMqaLogitsPrefillKernelInput>,
    pub prefill_topk: Vec<DsaTopkPrefillKernelInput>,
    pub decode_logits: Option<DsaPagedMqaLogitsDecodeKernelInput>,
    pub candidates: CandidateWork,
    pub decode_topk: Option<DsaPersistentTopkDecodeKernelInput>,
}

/// The candidate calls of a step: one per prefill logits matrix, one for the decode rows.
pub(crate) struct CandidateWork {
    pub prefill: Vec<CandidateBlockKernelInput>,
    pub decode: Option<CandidateBlockKernelInput>,
}

/// Pure input collapse.
///
/// - Prefill request `(q, ctx)` scores `q` queries against `ctx / ratio`
///   compressed keys (at least one; at least the call's query count, see
///   below).
/// - Decode rows collapse to one uniform `(batch, mean compressed context)`
///   cell: the paged kernel's scheduler splits the summed context evenly over
///   SMs, so total work follows the sum, which the mean preserves.
/// - The candidate calls take the longest decode row: DeepSelect lasts as long as
///   it (24 rows of 1000 keys beside 24 of 100000: 31.4 us, 30.5 for 48 of 100000,
///   12.4 for 48 of their mean); the others hardly depend on the rows' keys.
pub(crate) fn derive_work(input: &PagedTokenIndexerOpInput, ratio: u32, max_model_len: u32) -> IndexerWork {
    let mut gathered_keys = 0_u32;
    let mut prefill_logits = Vec::with_capacity(input.prefill_query_context_pairs.len());
    for &(queries, context) in &input.prefill_query_context_pairs {
        let keys = (context / ratio).max(1);
        gathered_keys = gathered_keys
            .checked_add(keys)
            .expect("gathered index keys must fit u32");
        let per_call = (INDEXER_MAX_LOGITS_ELEMS / keys).max(1);
        prefill_logits.extend((0..queries).step_by(per_call as usize).map(|first| {
            // The causal-tail rows have no cell with num_keys < num_queries. A
            // short chunk with fewer compressed keys than queries (ctx < ratio
            // x chunk: every fresh chunk of a ratio-2 layer) is priced at the
            // nearest runnable shape, num_keys = num_queries. (vLLM's spans
            // there: query i sees (prefix + 1 + i) / ratio keys.)
            let num_queries = per_call.min(queries - first);
            DsaMqaLogitsPrefillKernelInput {
                num_queries,
                num_keys: keys.max(num_queries),
            }
        }));
    }

    let rows = input.decode_kv_lens.len() as u64;
    let row_keys = input
        .decode_kv_lens
        .iter()
        .map(|&kv| ((u64::from(kv) + 1) / u64::from(ratio)).max(1));
    let decode_keys: u64 = row_keys.clone().sum();
    let decode_logits = (rows > 0).then(|| DsaPagedMqaLogitsDecodeKernelInput {
        batch_size: rows as u32,
        context_len: u32::try_from(decode_keys.div_ceil(rows))
            .expect("mean decode context must fit u32"),
    });
    // The cooperative top-k runs every row in one wave, so it lasts as long as
    // its longest row; the persistent one streams rows and follows the mean.
    let decode_topk = decode_logits.as_ref().map(|logits| {
        let mean = DsaPersistentTopkDecodeKernelInput {
            batch_size: logits.batch_size,
            context_len: logits.context_len,
        };
        if !runs_cooperative(&mean) {
            return mean;
        }
        let longest = row_keys.clone().max().unwrap_or(1);
        DsaPersistentTopkDecodeKernelInput {
            context_len: u32::try_from(longest).expect("decode context must fit u32"),
            ..mean
        }
    });
    let requests: Vec<_> = input.prefill_query_context_pairs.iter().map(|&(queries, context)| (context - queries, queries)).collect();
    let budget = VllmPrefillBudget::new(ratio, u64::from(VLLM_INDEXER_MAX_LOGITS_MB) << 20, max_model_len);
    let candidates = CandidateWork {
        prefill: plan_prefill_chunks(&requests, &budget)
            .unwrap_or_else(|reason| panic!("invalid prefill indexer batch: {reason}"))
            .iter()
            .map(|chunk| CandidateBlockKernelInput { num_queries: chunk.rows, context_len: chunk.matrix_keys })
            .collect(),
        decode: row_keys.clone().max().map(|longest| CandidateBlockKernelInput {
            num_queries: rows as u32,
            context_len: u32::try_from(longest).expect("decode context must fit u32"),
        }),
    };

    IndexerWork {
        prefill_k_gather: ElementwiseKernelInput {
            num_tokens: gathered_keys,
        },
        prefill_topk: prefill_logits
            .iter()
            .map(|call| DsaTopkPrefillKernelInput {
                num_queries: call.num_queries,
                num_keys: call.num_keys,
            })
            .collect(),
        prefill_logits,
        decode_logits,
        candidates,
        decode_topk,
    }
}

#[cfg(test)]
mod tests {
    use crate::compound::paged_token_indexer::*;

    fn cfg(ratio: u32, candidate: CandidateRole) -> PagedTokenIndexerOpConfig {
        PagedTokenIndexerOpConfig {
            gpu_name: "NVIDIA B200".into(),
            compress_ratio: ratio,
            num_heads: 32.into(),
            head_dim: 128.into(),
            index_topk: 512,
            page_block_size: 128 / ratio,
            max_model_len: 131_072,
            candidate,
            logits_prefill_backends: vec!["deepgemm_fp8"],
            logits_decode_backends: vec!["deepgemm_fp8"],
            topk_prefill_backends: vec!["vllm_cuda"],
            topk_decode_backends: vec!["vllm_cuda"],
            elementwise_backends: vec!["triton"],
            candidate_blocks: CandidateBlocks { topk_blocks: 2048, block_size: 8 },
            candidate_topk_backends: vec!["vllm_torch_topk"],
            candidate_mask_backends: vec!["vllm_triton"],
        }
    }

    #[test]
    fn decode_rows_collapse_to_mean_compressed_context_and_prefill_stays_per_request() {
        let work = derive_work(
            &PagedTokenIndexerOpInput {
                prefill_query_context_pairs: vec![(128, 128), (3, 1000)],
                decode_kv_lens: vec![1303, 4243],
            },
            2,
            131_072,
        );
        let decode = work.decode_logits.unwrap();
        assert_eq!((decode.batch_size, decode.context_len), (2, 1387));
        let shapes: Vec<_> = work
            .prefill_logits
            .iter()
            .map(|s| (s.num_queries, s.num_keys))
            .collect();
        // 64 compressed keys < 128 queries: priced at num_keys = num_queries.
        assert_eq!(shapes, vec![(128, 128), (3, 500)]);
        assert_eq!(work.prefill_k_gather.num_tokens, 564);
        // Each logits call selects once; the cooperative top-k lasts as long as its longest row.
        assert_eq!(work.prefill_topk.iter().map(|s| (s.num_queries, s.num_keys)).collect::<Vec<_>>(), shapes);
        let topk = work.decode_topk.unwrap();
        assert_eq!((topk.batch_size, topk.context_len), (2, 2122));
    }

    #[test]
    fn prefill_logits_past_the_budget_split_on_the_query_axis() {
        let shapes = |queries, context, ratio| {
            derive_work(
                &PagedTokenIndexerOpInput {
                    prefill_query_context_pairs: vec![(queries, context)],
                    decode_kv_lens: vec![],
                },
                ratio,
                1 << 20,
            )
            .prefill_logits
            .iter()
            .map(|s| (s.num_queries, s.num_keys))
            .collect::<Vec<_>>()
        };
        // 2048 x 65536 is exactly the budget: one call.
        assert_eq!(shapes(2048, 131_072, 2), [(2048, 65_536)]);
        assert_eq!(shapes(2048, 131_072, 1), [(1024, 131_072); 2]);
        // A 1M-key chunk runs 16 calls of 128 queries; a ragged tail keeps
        // its remainder.
        assert_eq!(shapes(2048, 1_048_576, 1), [(128, 1_048_576); 16]);
        assert_eq!(shapes(200, 1_048_576, 1), [(128, 1_048_576), (72, 1_048_576)]);
    }

    #[test]
    fn ratio_sets_index_domain_and_page_block_and_roles_add_one_leaf() {
        let r2 = PagedTokenIndexerOp::resolve(&cfg(2, CandidateRole::None));
        assert_eq!(
            (r2.decode_logits.max_model_len.get(), r2.decode_logits.block_size),
            (65_536, 64)
        );
        assert!(r2.candidates.is_none());
        let r1 = PagedTokenIndexerOp::resolve(&cfg(1, CandidateRole::Consumer));
        assert_eq!(
            (r1.decode_logits.max_model_len.get(), r1.decode_logits.block_size),
            (131_072, 128)
        );
        let Some(CandidateConfig::Mask(mask)) = r1.candidates else { panic!("a consumer masks") };
        assert_eq!(mask.rows, CandidateRows::Decode { row_width: 131_072 });
    }

    /// Catches a candidate call per prefill request (vLLM packs them into one
    /// matrix), a pack priced at the keys its rows see instead of its width, and
    /// a decode batch priced at its mean row.
    #[test]
    fn candidate_calls_follow_the_packed_matrix_and_the_longest_decode_row() {
        let work = derive_work(
            &PagedTokenIndexerOpInput {
                prefill_query_context_pairs: vec![(128, 8_128), (1000, 1000)],
                decode_kv_lens: vec![999, 99_999],
            },
            1,
            131_072,
        );
        assert_eq!(work.candidates.prefill, [CandidateBlockKernelInput { num_queries: 1128, context_len: 9_128 }]);
        assert_eq!(work.candidates.decode, Some(CandidateBlockKernelInput { num_queries: 2, context_len: 100_000 }));
    }

    #[test]
    fn decode_topk_past_the_cooperative_rows_follows_the_mean() {
        let topk = |rows: usize| {
            let mut decode_kv_lens = vec![1999; rows - 1];
            decode_kv_lens.push(9999);
            let input = PagedTokenIndexerOpInput { prefill_query_context_pairs: vec![], decode_kv_lens };
            derive_work(&input, 1, 131_072).decode_topk.unwrap()
        };
        assert!(runs_cooperative(&topk(64)) && topk(64).context_len == 10_000);
        assert!(!runs_cooperative(&topk(65)) && topk(65).context_len == 2124);
    }
}
