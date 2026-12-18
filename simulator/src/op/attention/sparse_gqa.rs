//! Sparse GQA attention compound op: the optional cache write and the sparse
//! attention calls that read the indexer's selection, for one step
//! (`models/qwen4_exp/nvidia/qsa.py` `_run_qsa` / `Qwen4ExpQSAImpl.forward`).
//!
//! Leaves, in launch order:
//!
//! ```text
//! [kv_append]       kv_cache_append            one program per slot_mapping row
//! attn_uniform      sparse_gqa_paged_attention decode rows, prefill_config = false
//! attn_prefill_cfg  sparse_gqa_paged_attention prefill rows, the prefill backend
//! ```
//!
//! `kv_append` exists only when the main K/V write is its own launch; under
//! `use_fused_qsa_prepare` the fused prepare writes the cache and the leaf is
//! absent (empty `kv_append_backends`). The output is never zero-filled: the
//! attention writes every row.
//!
//! The decode rows (the leading `num_decode_tokens`) and the prefill rows are
//! two launches. Decode rows run vLLM's Triton kernel with the uniform launch
//! table. Prefill rows run `prefill_attention_backends`: FlashInfer's
//! token-sparse paged prefill (`flashinfer_ts`) where `is_flashinfer_qsa_supported`
//! holds, else the Triton kernel with the prefill table. The FlashInfer path
//! also runs a host `plan()` per call (~0.35 ms on B200), which is host time
//! and is not modeled.
//!
//! Rows are independent programs and a row's work is set by its context, so
//! each launch is priced as the row-weighted mean of per-row times at that
//! launch's row count. Two context groups carry that mean: rows below the
//! selection budget (`context < token_topk`) attend their whole context, rows
//! at or above it attend the budget. Each group is priced at its own mean
//! context. The leaf logs both groups ([`SparseGqaAttentionLog`]).
//!
//! A prefill chunk of at most `max_decode_query_len` tokens counts as a decode
//! row in the framework's split (`split_decodes_and_prefills`); the op keeps
//! every chunk on the prefill side, as the indexer does.

use std::sync::Arc;

use crate::timing::bridge::DType;
use crate::timing::kernels::{
    KvCacheAppendKernel, KvCacheAppendKernelConfig, KvCacheAppendKernelInput,
    SparseGqaPagedAttentionKernel, SparseGqaPagedAttentionKernelConfig,
    SparseGqaPagedAttentionKernelInput,
};
use crate::timing::slot_input::SparseGqaAttentionLog;
use crate::timing::{
    BuildError, CostNode, CostTreeBuilder, Evaluator, LeafMetrics, PerfApiBridge, Probe,
};

/// vLLM's paged KV layout and its one static FP8 scale.
const CACHE_LAYOUT: &str = "NHD";
const KV_SCALE_GRANULARITY: &str = "tensor";

#[derive(Clone, Debug)]
pub struct SparseGqaAttentionOpConfig {
    pub gpu_name: String,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    /// Tokens the indexer selects per row.
    pub token_topk: u32,
    pub compress_ratio: u32,
    pub kv_block_size: u32,
    /// Query rows of every decode request.
    pub decode_query_len: u32,
    /// The framework's longest decode query, `1 + num_speculative_tokens`.
    pub max_decode_query_len: u32,
    pub activation_dtype: DType,
    pub kv_dtype: DType,
    /// Empty when the fused prepare writes the cache.
    pub kv_append_backends: Vec<&'static str>,
    /// The decode rows' backends.
    pub attention_backends: Vec<&'static str>,
    /// The prefill rows' backends.
    pub prefill_attention_backends: Vec<&'static str>,
}

#[derive(Clone, Debug)]
pub struct SparseGqaAttentionOpResolved {
    pub kv_append: Option<KvCacheAppendKernelConfig>,
    pub attn_uniform: SparseGqaPagedAttentionKernelConfig,
    pub attn_prefill_cfg: SparseGqaPagedAttentionKernelConfig,
    pub decode_query_len: u32,
    pub max_decode_query_len: u32,
    /// Context at which a row's selection reaches the budget (`token_topk`).
    pub saturation_context: u32,
}

/// One step as the attention calls see it.
#[derive(Clone, Debug, Default)]
pub struct SparseGqaAttentionOpInput {
    /// Rows the cache write launches over: `slot_mapping`'s length, the padded
    /// rows under a FULL graph (a padded row's slot is -1, so its program
    /// returns without writing).
    pub append_rows: u32,
    /// Rows the decode launch covers (graph-padded under a FULL graph).
    pub decode_rows: u32,
    /// `(cached prefix, new tokens)` of each prefill chunk.
    pub prefill_chunks: Vec<(u32, u32)>,
    /// Context of each decode request, its query rows included.
    pub decode_kv_lens: Vec<u32>,
}

/// `(rows, mean context)` of the rows below the selection budget and of the
/// rows at or above it; a group with no rows has zero rows.
pub type ContextGroups = [(u32, u32); 2];

/// The leaf inputs of one step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparseGqaAttentionPlan {
    pub append_rows: u32,
    pub decode_rows: u32,
    pub decode_groups: ContextGroups,
    pub prefill_rows: u32,
    pub prefill_groups: ContextGroups,
}

pub struct SparseGqaAttentionOp {
    pub name: String,
    kv_append: Option<Arc<KvCacheAppendKernel>>,
    attn_uniform: Arc<SparseGqaPagedAttentionKernel>,
    attn_prefill_cfg: Arc<SparseGqaPagedAttentionKernel>,
    resolved: SparseGqaAttentionOpResolved,
}

impl SparseGqaAttentionOp {
    /// Expand the op config into its kernel configs. Pure.
    pub fn resolve_config(cfg: &SparseGqaAttentionOpConfig) -> SparseGqaAttentionOpResolved {
        assert!(
            cfg.decode_query_len >= 1 && cfg.decode_query_len <= cfg.max_decode_query_len,
            "decode query length {} outside 1..={}",
            cfg.decode_query_len,
            cfg.max_decode_query_len
        );
        let gpu = &cfg.gpu_name;
        let attention = |backends: &[&'static str], prefill_config: bool| {
            SparseGqaPagedAttentionKernelConfig {
                backends: backends.to_vec(),
                gpu_name: gpu.clone(),
                num_q_heads: cfg.num_q_heads.into(),
                num_kv_heads: cfg.num_kv_heads.into(),
                head_dim: cfg.head_dim.into(),
                token_topk: cfg.token_topk,
                compress_ratio: cfg.compress_ratio,
                // An FP8 cache takes FP8 queries (`nvidia/qsa.py` `q_dtype`).
                q_dtype: if cfg.kv_dtype == DType::Fp8E4m3 {
                    DType::Fp8E4m3
                } else {
                    cfg.activation_dtype
                },
                kv_dtype: cfg.kv_dtype,
                prefill_config,
            }
        };
        SparseGqaAttentionOpResolved {
            kv_append: (!cfg.kv_append_backends.is_empty()).then(|| KvCacheAppendKernelConfig {
                backends: cfg.kv_append_backends.clone(),
                gpu_name: gpu.clone(),
                num_kv_heads: cfg.num_kv_heads.into(),
                head_dim: cfg.head_dim.into(),
                head_dim_v: None,
                block_size: cfg.kv_block_size,
                input_dtype: cfg.activation_dtype,
                kv_dtype: cfg.kv_dtype,
                cache_layout: CACHE_LAYOUT.to_string(),
                scale_granularity: KV_SCALE_GRANULARITY.to_string(),
            }),
            attn_uniform: attention(&cfg.attention_backends, false),
            attn_prefill_cfg: attention(&cfg.prefill_attention_backends, true),
            decode_query_len: cfg.decode_query_len,
            max_decode_query_len: cfg.max_decode_query_len,
            saturation_context: cfg.token_topk,
        }
    }

    pub fn build(
        name: String,
        resolved: SparseGqaAttentionOpResolved,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        let r = resolved.clone();
        Ok(Self {
            kv_append: r
                .kv_append
                .map(|cfg| KvCacheAppendKernel::build(format!("{name}.kv_append"), cfg, bridge))
                .transpose()?
                .map(Arc::new),
            attn_uniform: Arc::new(SparseGqaPagedAttentionKernel::build(
                format!("{name}.attn_uniform"),
                r.attn_uniform,
                bridge,
            )?),
            attn_prefill_cfg: Arc::new(SparseGqaPagedAttentionKernel::build(
                format!("{name}.attn_prefill_cfg"),
                r.attn_prefill_cfg,
                bridge,
            )?),
            name,
            resolved,
        })
    }

    pub fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        let mut slots = Vec::new();
        if let Some(kv_append) = &self.kv_append {
            slots.push(leaf(builder, &self.name, "kv_append", &**kv_append));
        }
        slots.push(leaf(
            builder,
            &self.name,
            "attn_uniform",
            &*self.attn_uniform,
        ));
        slots.push(leaf(
            builder,
            &self.name,
            "attn_prefill_cfg",
            &*self.attn_prefill_cfg,
        ));
        CostNode::Sum(slots)
    }

    pub fn eval(&self, input: &SparseGqaAttentionOpInput, ev: &mut Evaluator) {
        let p = plan(&self.resolved, input);

        if let Some(kv_append) = &self.kv_append {
            let append = KvCacheAppendKernelInput {
                num_tokens: p.append_rows,
            };
            let metrics = if p.append_rows == 0 {
                LeafMetrics::ZERO
            } else {
                kv_append.eval(&append)
            };
            ev.push(metrics, || append.clone().into());
        }

        for (kernel, rows, groups) in [
            (&self.attn_uniform, p.decode_rows, p.decode_groups),
            (&self.attn_prefill_cfg, p.prefill_rows, p.prefill_groups),
        ] {
            let metrics = if rows == 0 {
                LeafMetrics::ZERO
            } else {
                row_weighted(&groups, |context_len| {
                    kernel.eval(&SparseGqaPagedAttentionKernelInput {
                        num_rows: rows,
                        context_len,
                    })
                })
            };
            let log = SparseGqaAttentionLog {
                num_rows: rows,
                context_groups: groups,
            };
            ev.push(metrics, || log.into());
        }
    }
}

/// Row-weighted mean of the per-group times, each at the launch's row count.
fn row_weighted(groups: &ContextGroups, mut eval: impl FnMut(u32) -> LeafMetrics) -> LeafMetrics {
    let rows: u32 = groups.iter().map(|&(n, _)| n).sum();
    let mut metrics = LeafMetrics::ZERO;
    for &(n, context_len) in groups {
        if n > 0 {
            let mut part = eval(context_len);
            part.scale(n as f32 / rows as f32);
            metrics.add_fanin(part);
        }
    }
    metrics
}

fn leaf<K: Probe>(builder: &mut CostTreeBuilder, name: &str, slot: &str, kernel: &K) -> CostNode {
    builder.leaf(
        format!("{name}.{slot}"),
        kernel.kind(),
        kernel.describe_config(),
    )
}

/// Rows below and at or above the selection budget, each with its mean
/// context, from `(first, last)` context runs of consecutive rows.
fn context_groups(saturation: u64, runs: impl IntoIterator<Item = (u64, u64)>) -> ContextGroups {
    let mut groups = [(0u64, 0u64); 2];
    for (first, last) in runs {
        let split = last.min(saturation.saturating_sub(1));
        for (group, lo, hi) in [(0, first, split), (1, first.max(split + 1), last)] {
            if lo <= hi {
                groups[group].0 += hi - lo + 1;
                groups[group].1 += (lo + hi) * (hi - lo + 1) / 2;
            }
        }
    }
    groups.map(|(n, sum)| {
        if n == 0 {
            (0, 0)
        } else {
            (n as u32, ((sum + n / 2) / n) as u32)
        }
    })
}

/// Every leaf input of one step. Pure.
pub fn plan(
    r: &SparseGqaAttentionOpResolved,
    input: &SparseGqaAttentionOpInput,
) -> SparseGqaAttentionPlan {
    let q = u64::from(r.decode_query_len);
    let saturation = u64::from(r.saturation_context);
    let real_decode_rows = r.decode_query_len * input.decode_kv_lens.len() as u32;
    assert!(
        input.decode_rows >= real_decode_rows,
        "decode launch of {} rows below the {real_decode_rows} real decode rows",
        input.decode_rows
    );
    // Rows at positions kv - q .. kv - 1 see kv - q + 1 .. kv tokens.
    let decode_groups = context_groups(
        saturation,
        input.decode_kv_lens.iter().map(|&kv| {
            let kv = u64::from(kv);
            assert!(
                kv >= q,
                "decode context {kv} shorter than its {q} query rows"
            );
            (kv - q + 1, kv)
        }),
    );
    // A row at position prefix + i sees prefix + i + 1 tokens.
    let chunks = input.prefill_chunks.iter().filter(|&&(_, new)| new > 0);
    let prefill_groups = context_groups(
        saturation,
        chunks
            .clone()
            .map(|&(p, n)| (u64::from(p) + 1, u64::from(p) + u64::from(n))),
    );
    SparseGqaAttentionPlan {
        append_rows: input.append_rows,
        decode_rows: input.decode_rows,
        decode_groups,
        prefill_rows: chunks.map(|&(_, n)| n).sum(),
        prefill_groups,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resolved() -> SparseGqaAttentionOpResolved {
        SparseGqaAttentionOp::resolve_config(&SparseGqaAttentionOpConfig {
            gpu_name: "NVIDIA B200".into(),
            num_q_heads: 24,
            num_kv_heads: 2,
            head_dim: 256,
            token_topk: 2048,
            compress_ratio: 4,
            kv_block_size: 3200,
            decode_query_len: 4,
            max_decode_query_len: 4,
            activation_dtype: DType::Bf16,
            kv_dtype: DType::Fp8E4m3,
            kv_append_backends: vec![],
            attention_backends: vec!["vllm_triton"],
            prefill_attention_backends: vec!["flashinfer_ts"],
        })
    }

    #[test]
    fn configs_key_the_profiled_rows() {
        let r = resolved();
        assert!(r.kv_append.is_none());
        assert!(!r.attn_uniform.prefill_config && r.attn_prefill_cfg.prefill_config);
        assert_eq!(r.attn_uniform.backends, ["vllm_triton"]);
        assert_eq!(r.attn_prefill_cfg.backends, ["flashinfer_ts"]);
        assert_eq!(r.attn_uniform.q_dtype, DType::Fp8E4m3);
    }

    #[test]
    fn verify_rows_take_the_decode_launch_only() {
        let p = plan(
            &resolved(),
            &SparseGqaAttentionOpInput {
                append_rows: 16,
                decode_rows: 16,
                prefill_chunks: vec![],
                decode_kv_lens: vec![100, 200, 300, 400],
            },
        );
        // The mean over rows 97..=100, 197..=200, ...: 248.5 rounds to 249.
        assert_eq!(p.decode_groups, [(16, 249), (0, 0)]);
        assert_eq!((p.prefill_rows, p.prefill_groups), (0, [(0, 0), (0, 0)]));
    }

    #[test]
    fn prefill_context_is_the_causal_row_mean() {
        let p = plan(
            &resolved(),
            &SparseGqaAttentionOpInput {
                append_rows: 2048,
                decode_rows: 0,
                prefill_chunks: vec![(126976, 2048)],
                decode_kv_lens: vec![],
            },
        );
        assert_eq!(p.decode_rows, 0);
        assert_eq!(p.prefill_rows, 2048);
        assert_eq!(p.prefill_groups, [(0, 0), (2048, 126976 + 1025)]);
    }

    /// A fresh chunk beside long decode requests: each launch splits its own
    /// rows at the 2048-token budget.
    #[test]
    fn each_launch_splits_its_rows_at_the_selection_budget() {
        let p = plan(
            &resolved(),
            &SparseGqaAttentionOpInput {
                append_rows: 3008,
                decode_rows: 8,
                prefill_chunks: vec![(1000, 3000)],
                decode_kv_lens: vec![50_000, 8],
            },
        );
        // Chunk rows see 1001..=4000: 1047 rows at 1001..=2047, 1953 at 2048..=4000.
        let mean = |n: u64, s: u64| ((s + n / 2) / n) as u32;
        assert_eq!(
            p.prefill_groups,
            [
                (1047, mean(1047, (1001 + 2047) * 1047 / 2)),
                (1953, mean(1953, (2048 + 4000) * 1953 / 2))
            ]
        );
        // Decode rows see 49997..=50000 and 5..=8.
        assert_eq!(p.decode_groups, [(4, 7), (4, 49999)]);
    }

    #[test]
    #[should_panic(expected = "real decode rows")]
    fn the_decode_launch_covers_every_decode_row() {
        plan(
            &resolved(),
            &SparseGqaAttentionOpInput {
                append_rows: 8,
                decode_rows: 4,
                prefill_chunks: vec![],
                decode_kv_lens: vec![64, 64],
            },
        );
    }

    #[test]
    fn the_step_time_is_the_row_weighted_group_mean() {
        let metrics = row_weighted(&[(1, 100), (3, 9000)], |context| LeafMetrics {
            m: crate::timing::Metrics4 {
                time_ms: context as f32,
                flops: 0.0,
                bytes: 0.0,
                energy_j: 0.0,
            },
            coverage: crate::timing::CoverageFlags::EMPTY,
            backend_index: 0,
        });
        assert!((metrics.m.time_ms - (100.0 + 3.0 * 9000.0) / 4.0).abs() < 1e-3);
        assert_eq!(metrics.backend_index, 0);
    }
}
