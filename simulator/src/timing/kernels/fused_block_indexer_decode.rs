//! A request group reads its paged MXFP4 index cache once to select blocks
//! for all verify rows. The context axis counts original tokens including
//! the group's final query, before pooling or grouping keys into blocks.

use crate::timing::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::timing::cache::{CacheKind, Extrapolation};
use crate::timing::kernels::engine::{register_kernel, KernelSpec};
use crate::timing::sweep::{Axis, SweepGrid};
use crate::timing::{KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct FusedBlockIndexerDecodeKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub next_n: u32,
    pub num_heads: u32,
    pub head_dim: u32,
    pub compress_ratio: u32,
    pub block_size: u32,
    pub page_size: u32,
    pub top_k: u32,
    #[compute_dtype]
    pub dtype: DType,
    pub max_context_len: u32,
    /// Largest request count to profile; older configurations covered 512.
    #[serde(default = "default_max_batch_size")]
    pub max_batch_size: u32,
}

fn default_max_batch_size() -> u32 {
    512
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct FusedBlockIndexerDecodeKernelInput {
    pub batch_size: u32,
    pub context_len: u32,
}

pub struct FusedBlockIndexerDecodeSpec;

impl KernelSpec for FusedBlockIndexerDecodeSpec {
    type Config = FusedBlockIndexerDecodeKernelConfig;
    type Input = FusedBlockIndexerDecodeKernelInput;
    const KIND: KernelKind = "fused_block_indexer_decode";

    fn sweep_grid(c: &Self::Config) -> SweepGrid {
        // If every block fits in the output, selection only enumerates the
        // block IDs. Measure both sides of that change in launch shape.
        let short = c.block_size * c.top_k;
        let mut contexts = vec![1, short, short + 1];
        let upper = c.max_context_len.max(2).next_power_of_two();
        let mut n = (short + 1).next_power_of_two();
        while n <= upper {
            contexts.push(n);
            n *= 2;
        }
        contexts.retain(|&n| n <= upper);
        if contexts.len() == 1 {
            contexts.push(short);
        }
        SweepGrid::new(vec![
            Axis::values((0..=c.max_batch_size.max(2).ilog2()).map(|i| 1u32 << i)),
            Axis::values(contexts),
        ])
    }

    fn cache_kind(_: &'static str) -> CacheKind {
        CacheKind::Cache2DLinear(Extrapolation::Product)
    }

    fn validate_config(c: &Self::Config) -> anyhow::Result<()> {
        anyhow::ensure!(
            (c.num_heads, c.head_dim, c.compress_ratio, c.block_size, c.page_size, c.top_k)
                == (16, 128, 4, 16, 64, 128)
                && c.dtype == DType::Mxfp4E2m1 && (1..=9).contains(&c.next_n)
                && (1..=1_048_576).contains(&c.max_context_len) && c.max_batch_size.is_power_of_two(),
            "fused block selection requires 16x128 MXFP4, 4:1 pooling, 64-key pages, 16-token blocks, top-128, at most nine rows and 65536 blocks"
        );
        Ok(())
    }

    fn enumerate(c: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_2d(|batch_size, context_len| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("batch_size", batch_size as u32)
                .with("context_len", context_len as u32)
                .with("next_n", c.next_n)
                .with("num_heads", c.num_heads)
                .with("head_dim", c.head_dim)
                .with("compress_ratio", c.compress_ratio)
                .with("block_size", c.block_size)
                .with("page_size", c.page_size)
                .with("top_k", c.top_k)
                .with("dtype", c.dtype.as_str())
        })
    }
}

register_kernel!(FusedBlockIndexerDecodeKernel, FusedBlockIndexerDecodeSpec);
