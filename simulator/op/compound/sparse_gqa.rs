//! Sparse GQA attention compound op: every row reads the groups the indexer
//! selected for it from the paged cache. The gate is part of both launches, and
//! they write every row, so nothing clears the output first.
//!
//! Two fixed leaves, in launch order (vLLM v0.36.0
//! `models/qwen4_exp/nvidia/qsa.py:590-646`, FP8 cache on SM100):
//!
//! ```text
//! attn_decode    sparse_gqa_paged_attention   the decode/verify rows, one launch
//! attn_prefill   block_sparse_gqa_prefill     the prefill rows, one launch
//! ```
//!
//! A launch over rows of different contexts is priced as the row-weighted mean
//! of its groups' times, each at the launch's row count. The decode rows form
//! two groups: those below the selection budget (`context < token_topk`) attend
//! their whole context, the others attend the budget. The prefill rows form one
//! group per chunk. The leaves log their groups ([`SparseGqaAttentionLog`]).

use std::sync::Arc;

use kernel::bridge::DType;
use kernel::kernels::{
    BlockSparseGqaPrefillKernel, BlockSparseGqaPrefillKernelConfig,
    BlockSparseGqaPrefillKernelInput, SparseGqaPagedAttentionKernel,
    SparseGqaPagedAttentionKernelConfig, SparseGqaPagedAttentionKernelInput,
};
use kernel::slot_input::SparseGqaAttentionLog;
use kernel::{
    BuildError, CostNode, CostTreeBuilder, Evaluator, LeafMetrics, PerfApiBridge, Probe,
};

/// Neighbouring prefill rows that share one tile (vLLM v0.36.0
/// `ops/qsa_flashinfer.py` `GROUP_SIZE`).
const PREFILL_GROUP_SIZE: u32 = 8;

#[derive(Clone, Debug)]
pub struct SparseGqaAttentionOpConfig {
    pub gpu_name: String,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    /// Tokens the indexer selects per row.
    pub token_topk: u32,
    pub compress_ratio: u32,
    /// Query rows of every decode request.
    pub decode_query_len: u32,
    pub q_dtype: DType,
    pub kv_dtype: DType,
    pub decode_backends: Vec<&'static str>,
    pub prefill_backends: Vec<&'static str>,
}

#[derive(Clone, Debug)]
pub struct SparseGqaAttentionOpResolved {
    pub decode: SparseGqaPagedAttentionKernelConfig,
    pub prefill: BlockSparseGqaPrefillKernelConfig,
    pub decode_query_len: u32,
    /// Context at which a row's selection reaches the budget (`token_topk`).
    pub saturation_context: u32,
}

/// One step as the attention sees it.
#[derive(Clone, Debug, Default)]
pub struct SparseGqaAttentionOpInput {
    /// Requests the decode launch covers (graph-padded under a FULL graph).
    pub decode_requests: u32,
    /// Context of each real decode request, its query rows included.
    pub decode_kv_lens: Vec<u32>,
    /// `(cached prefix, new tokens)` of each prefill chunk.
    pub prefill_chunks: Vec<(u32, u32)>,
}

/// The two launches of one step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SparseGqaAttentionPlan {
    pub decode: RowGroups,
    pub prefill: RowGroups,
}

/// The rows of one launch (none: it does not run), and `(rows, context)` of
/// each group of them that is priced at one context.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RowGroups {
    pub num_rows: u32,
    pub context_groups: Vec<(u32, u32)>,
}

pub struct SparseGqaAttentionOp {
    pub name: String,
    decode: Arc<SparseGqaPagedAttentionKernel>,
    prefill: Arc<BlockSparseGqaPrefillKernel>,
    resolved: SparseGqaAttentionOpResolved,
}

impl SparseGqaAttentionOp {
    /// Expand the op config into its kernel configs. Pure.
    pub fn resolve_config(cfg: &SparseGqaAttentionOpConfig) -> SparseGqaAttentionOpResolved {
        assert!(cfg.decode_query_len >= 1, "a decode request has at least one row");
        SparseGqaAttentionOpResolved {
            decode: SparseGqaPagedAttentionKernelConfig {
                backends: cfg.decode_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                num_q_heads: cfg.num_q_heads.into(),
                num_kv_heads: cfg.num_kv_heads.into(),
                head_dim: cfg.head_dim.into(),
                token_topk: cfg.token_topk,
                compress_ratio: cfg.compress_ratio,
                q_dtype: cfg.q_dtype,
                kv_dtype: cfg.kv_dtype,
            },
            prefill: BlockSparseGqaPrefillKernelConfig {
                backends: cfg.prefill_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                num_q_heads: cfg.num_q_heads.into(),
                num_kv_heads: cfg.num_kv_heads.into(),
                head_dim: cfg.head_dim.into(),
                block_topk: cfg.token_topk / cfg.compress_ratio,
                block_size: cfg.compress_ratio,
                group_size: PREFILL_GROUP_SIZE,
                q_dtype: cfg.q_dtype,
                kv_dtype: cfg.kv_dtype,
            },
            decode_query_len: cfg.decode_query_len,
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
            decode: Arc::new(SparseGqaPagedAttentionKernel::build(
                format!("{name}.attn_decode"),
                r.decode,
                bridge,
            )?),
            prefill: Arc::new(BlockSparseGqaPrefillKernel::build(
                format!("{name}.attn_prefill"),
                r.prefill,
                bridge,
            )?),
            name,
            resolved,
        })
    }

    pub fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        CostNode::Sum(vec![
            leaf(builder, &self.name, "attn_decode", &*self.decode),
            leaf(builder, &self.name, "attn_prefill", &*self.prefill),
        ])
    }

    pub fn eval(&self, input: &SparseGqaAttentionOpInput, ev: &mut Evaluator) {
        let p = plan(&self.resolved, input);
        let decode = row_weighted(&p.decode, |num_rows, context_len| {
            self.decode.eval(&SparseGqaPagedAttentionKernelInput { num_rows, context_len })
        });
        ev.push(decode, || p.decode.log().into());
        let prefill = row_weighted(&p.prefill, |num_rows, context_len| {
            self.prefill.eval(&BlockSparseGqaPrefillKernelInput { num_rows, context_len })
        });
        ev.push(prefill, || p.prefill.log().into());
    }
}

impl RowGroups {
    pub(crate) fn log(&self) -> SparseGqaAttentionLog {
        SparseGqaAttentionLog {
            num_rows: self.num_rows,
            context_groups: self.context_groups.clone(),
        }
    }
}

/// Row-weighted mean of the per-group times, each at the step's row count.
fn row_weighted(
    launch: &RowGroups,
    mut eval: impl FnMut(u32, u32) -> LeafMetrics,
) -> LeafMetrics {
    let rows: u32 = launch.context_groups.iter().map(|&(n, _)| n).sum();
    let mut metrics = LeafMetrics::ZERO;
    for &(n, context_len) in &launch.context_groups {
        let mut part = eval(launch.num_rows, context_len);
        part.scale(n as f32 / rows as f32);
        metrics.add_fanin(part);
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

/// Both launches of one step. Pure.
pub fn plan(
    r: &SparseGqaAttentionOpResolved,
    input: &SparseGqaAttentionOpInput,
) -> SparseGqaAttentionPlan {
    let q = u64::from(r.decode_query_len);
    let saturation = u64::from(r.saturation_context);
    // (rows, context sum) below and at or above the selection budget.
    let mut groups = [(0u64, 0u64); 2];
    for &kv in &input.decode_kv_lens {
        let kv = u64::from(kv);
        assert!(kv >= q, "decode context {kv} shorter than its {q} query rows");
        // Rows at positions kv - q .. kv - 1 see kv - q + 1 .. kv tokens.
        for context in kv - q + 1..=kv {
            let group = &mut groups[usize::from(context >= saturation)];
            group.0 += 1;
            group.1 += context;
        }
    }
    let mut context_groups: Vec<(u32, u32)> = groups
        .into_iter()
        .filter(|&(rows, _)| rows > 0)
        .map(|(rows, sum)| (rows as u32, ((sum + rows / 2) / rows) as u32))
        .collect();
    if context_groups.is_empty() && input.decode_requests > 0 {
        // Only padded requests: their rows select nothing.
        context_groups.push((input.decode_requests * r.decode_query_len, 1));
    }
    let prefill_groups: Vec<(u32, u32)> = input
        .prefill_chunks
        .iter()
        .filter(|&&(_, new)| new > 0)
        .map(|&(prefix, new)| (new, prefix + new))
        .collect();
    SparseGqaAttentionPlan {
        decode: RowGroups {
            num_rows: input.decode_requests * r.decode_query_len,
            context_groups,
        },
        prefill: RowGroups {
            num_rows: prefill_groups.iter().map(|&(rows, _)| rows).sum(),
            context_groups: prefill_groups,
        },
    }
}

#[cfg(test)]
mod tests {
    use crate::compound::sparse_gqa::*;

    fn resolved() -> SparseGqaAttentionOpResolved {
        SparseGqaAttentionOp::resolve_config(&SparseGqaAttentionOpConfig {
            gpu_name: "NVIDIA B200".into(),
            num_q_heads: 24,
            num_kv_heads: 2,
            head_dim: 256,
            token_topk: 2048,
            compress_ratio: 4,
            decode_query_len: 4,
            q_dtype: DType::Fp8E4m3,
            kv_dtype: DType::Fp8E4m3,
            decode_backends: vec!["vllm_triton"],
            prefill_backends: vec!["flashinfer_prims_ts"],
        })
    }

    #[test]
    fn decode_rows_split_at_the_selection_budget() {
        let input = SparseGqaAttentionOpInput {
            // Two padded requests beside the four real ones.
            decode_requests: 6,
            decode_kv_lens: vec![100, 200, 2049, 50_000],
            prefill_chunks: vec![],
        };
        let p = plan(&resolved(), &input);
        // Below: 97..=100, 197..=200, 2046 and 2047; above: 2048, 2049, 49997..=50000.
        let below = (4 * 97 + 6 + 4 * 197 + 6 + 2046 + 2047 + 5) / 10;
        let above = (2048 + 2049 + 4 * 49997 + 6 + 3) / 6;
        assert_eq!(p.decode, RowGroups { num_rows: 24, context_groups: vec![(10, below), (6, above)] });
        assert_eq!(p.prefill, RowGroups::default());
    }

    /// Decode and prefill rows are separate launches; each chunk is priced at
    /// its own context, and an empty chunk is no group.
    #[test]
    fn a_mixed_step_launches_both() {
        let input = SparseGqaAttentionOpInput {
            decode_requests: 1,
            decode_kv_lens: vec![8],
            prefill_chunks: vec![(126976, 2000), (0, 48), (10, 0)],
        };
        let p = plan(&resolved(), &input);
        assert_eq!(p.decode.num_rows, 4);
        assert_eq!(p.prefill, RowGroups { num_rows: 2048, context_groups: vec![(2000, 128976), (48, 48)] });
    }

    #[test]
    fn a_launch_takes_the_row_weighted_mean_of_its_groups() {
        let launch = RowGroups { num_rows: 4, context_groups: vec![(1, 100), (3, 9000)] };
        let metrics = row_weighted(&launch, |num_rows, context| LeafMetrics {
            m: kernel::Metrics4 {
                time_ms: (num_rows * context) as f32,
                flops: 0.0,
                bytes: 0.0,
                energy_j: 0.0,
            },
            coverage: kernel::CoverageFlags::EMPTY,
            backend_index: 0,
            routing_imbalance_ms: 0.0,
        });
        assert!((metrics.m.time_ms - (100.0 + 3.0 * 9000.0)).abs() < 1e-3);
    }
}
