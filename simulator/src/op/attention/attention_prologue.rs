//! The attention prologue of a shared-K/V MQA layer with a pooled-key block
//! indexer (MiniMax-M4 MSA2): what runs between the qkv/index projection and
//! the indexer's selection.
//!
//! - `Fused`: one launch (`qk_norm_rope_fp8_kv_write_pooled_index`) does the
//!   per-head Q/K RMSNorm and partial RoPE, writes the FP8 query and the FP8
//!   shared K/V vector, and pools, quantizes and stores the index keys of
//!   every decode request and prefill piece; the indexer is built with
//!   `keys_written_in_prologue`, so it prices no key compression or store.
//! - `Separate`: the q/k glue alone (`qk_norm_rope_fp8_kv_write`, shared-K/V
//!   form); the indexer then compresses and stores its own keys
//!   (`CompressedBlockIndexerOp`'s `k_compress`, `k_compress_decode`,
//!   `k_store`). The fused launch is the one a well-configured engine runs;
//!   the separate form prices a geometry the fused launch has no measured rows
//!   for (the TP attention rank's 128 / tp query heads).
//!
//! One leaf either way, priced on the step's rows (and, fused, the requests
//! the rows belong to).

use std::sync::Arc;

use crate::timing::bridge::DType;
use crate::timing::kernels::{
    QkNormRopeFp8KvWriteKernel, QkNormRopeFp8KvWriteKernelConfig, QkNormRopeFp8KvWriteKernelInput,
    QkNormRopeFp8KvWritePooledIndexKernel, QkNormRopeFp8KvWritePooledIndexKernelConfig,
    QkNormRopeFp8KvWritePooledIndexKernelInput,
};
use crate::timing::{BuildError, CostNode, CostTreeBuilder, Evaluator, LeafMetrics, PerfApiBridge};
use crate::unison::op::compound::Op;

/// The shared-K/V q/k glue: per-head RMSNorm of the rank's query heads and
/// the shared KV vector, RoPE on the leading `rope_dim` elements, FP8 query,
/// FP8 write of the vector into the `page_size`-token paged cache.
pub fn shared_kv_norm_rope_write_config(
    gpu_name: &str,
    backends: Vec<&'static str>,
    q_heads_per_rank: u32,
    head_dim: u32,
    rope_dim: u32,
    page_size: u32,
) -> QkNormRopeFp8KvWriteKernelConfig {
    QkNormRopeFp8KvWriteKernelConfig {
        backends,
        gpu_name: gpu_name.to_string(),
        num_qo_heads: q_heads_per_rank.into(),
        num_kv_heads: 1.into(),
        head_dim: head_dim.into(),
        page_size,
        input_dtype: DType::Bf16,
        kv_dtype: DType::Fp8E4m3,
        rope_dim: Some(rope_dim),
        shared_kv: true,
    }
}

/// Index-key geometry the fused prologue writes (the indexer's).
#[derive(Clone, Copy, Debug)]
pub struct PooledIndexKeys {
    pub head_dim: u32,
    pub rope_dim: u32,
    /// Rows pooled into one stored key (the indexer's `compress_ratio`).
    pub pool_tokens: u32,
    /// Tokens of a selection block.
    pub block_tokens: u32,
    /// Tokens per index-cache page.
    pub page_tokens: u32,
}

/// The fused prologue over the shared-K/V glue `glue` and index keys `index`
/// (NVFP4 keys, the official index cache).
pub fn pooled_index_prologue_config(
    glue: &QkNormRopeFp8KvWriteKernelConfig,
    backends: Vec<&'static str>,
    index: PooledIndexKeys,
) -> QkNormRopeFp8KvWritePooledIndexKernelConfig {
    assert!(
        glue.shared_kv,
        "the fused prologue writes one shared K/V vector"
    );
    assert_eq!(
        glue.num_kv_heads.get(),
        1,
        "the fused prologue writes one shared K/V vector"
    );
    QkNormRopeFp8KvWritePooledIndexKernelConfig {
        backends,
        gpu_name: glue.gpu_name.clone(),
        num_qo_heads: glue.num_qo_heads.clone(),
        head_dim: glue.head_dim.clone(),
        rope_dim: glue.rope_dim.unwrap_or(glue.head_dim.get()),
        page_size: glue.page_size,
        input_dtype: glue.input_dtype,
        kv_dtype: glue.kv_dtype,
        index_head_dim: index.head_dim,
        index_rope_dim: index.rope_dim,
        index_pool_tokens: index.pool_tokens,
        index_block_tokens: index.block_tokens,
        index_page_tokens: index.page_tokens,
        index_dtype: DType::Nvfp4E2m1,
    }
}

/// The resolved prologue: which of the two launches the layer runs.
#[derive(Clone, Debug)]
pub enum AttentionPrologueConfig {
    Fused(QkNormRopeFp8KvWritePooledIndexKernelConfig),
    Separate(QkNormRopeFp8KvWriteKernelConfig),
}

impl AttentionPrologueConfig {
    /// Whether the prologue writes the index keys (the indexer then does not).
    pub fn writes_index_keys(&self) -> bool {
        matches!(self, Self::Fused(_))
    }
}

pub enum AttentionPrologueOp {
    Fused(Op<QkNormRopeFp8KvWritePooledIndexKernel>),
    Separate(Op<QkNormRopeFp8KvWriteKernel>),
}

impl AttentionPrologueOp {
    /// `prefix.qk_norm_rope_fp8_kv_write_pooled_index` (fused, named after its
    /// kind) or `prefix.qk_norm_rope_kv_write` (separate).
    pub fn build(
        prefix: &str,
        cfg: &AttentionPrologueConfig,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        Ok(match cfg {
            AttentionPrologueConfig::Fused(c) => {
                let name = format!("{prefix}.qk_norm_rope_fp8_kv_write_pooled_index");
                Self::Fused(Op::new(
                    name.clone(),
                    Arc::new(QkNormRopeFp8KvWritePooledIndexKernel::build(
                        name,
                        c.clone(),
                        bridge,
                    )?),
                ))
            }
            AttentionPrologueConfig::Separate(c) => {
                let name = format!("{prefix}.qk_norm_rope_kv_write");
                Self::Separate(Op::new(
                    name.clone(),
                    Arc::new(QkNormRopeFp8KvWriteKernel::build(name, c.clone(), bridge)?),
                ))
            }
        })
    }

    pub fn compile(&self, b: &mut CostTreeBuilder) -> CostNode {
        match self {
            Self::Fused(op) => op.compile(b),
            Self::Separate(op) => op.compile(b),
        }
    }

    /// `rows` rows (graph padding included) of `requests` decode requests and
    /// prefill pieces; zero without rows.
    pub fn eval(&self, rows: u32, requests: u32, ev: &mut Evaluator) {
        match self {
            Self::Fused(op) => {
                // Padding rows belong to no request; every request has a row.
                let input = QkNormRopeFp8KvWritePooledIndexKernelInput {
                    num_tokens: rows,
                    num_requests: requests.clamp(1, rows.max(1)),
                };
                if rows == 0 {
                    ev.push(LeafMetrics::ZERO, || input.into());
                } else {
                    op.eval(&input, ev);
                }
            }
            Self::Separate(op) => {
                let input = QkNormRopeFp8KvWriteKernelInput { num_tokens: rows };
                if rows == 0 {
                    ev.push(LeafMetrics::ZERO, || input.into());
                } else {
                    op.eval(&input, ev);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Catches the fused config drifting from the glue it replaces (heads,
    /// head and RoPE dims, page) or from the indexer's key geometry.
    #[test]
    fn fused_config_carries_the_glue_and_index_geometry() {
        let glue = shared_kv_norm_rope_write_config(
            "NVIDIA B300",
            vec!["triton_shared_kv"],
            128,
            256,
            64,
            16,
        );
        assert_eq!(
            (glue.num_kv_heads.get(), glue.rope_dim, glue.shared_kv),
            (1, Some(64), true)
        );
        let keys = PooledIndexKeys {
            head_dim: 128,
            rope_dim: 64,
            pool_tokens: 4,
            block_tokens: 16,
            page_tokens: 128,
        };
        let cfg = pooled_index_prologue_config(&glue, vec!["cuda_one_launch"], keys);
        assert_eq!(cfg.backends, ["cuda_one_launch"]);
        assert_eq!(
            (
                cfg.num_qo_heads.get(),
                cfg.head_dim.get(),
                cfg.rope_dim,
                cfg.page_size
            ),
            (128, 256, 64, 16)
        );
        assert_eq!(
            (cfg.input_dtype, cfg.kv_dtype, cfg.index_dtype),
            (DType::Bf16, DType::Fp8E4m3, DType::Nvfp4E2m1)
        );
        assert_eq!(
            (
                cfg.index_head_dim,
                cfg.index_rope_dim,
                cfg.index_pool_tokens,
                cfg.index_block_tokens,
                cfg.index_page_tokens
            ),
            (128, 64, 4, 16, 128)
        );
    }
}
