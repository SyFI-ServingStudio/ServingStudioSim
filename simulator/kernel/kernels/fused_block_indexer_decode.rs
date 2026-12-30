//! A request group reads its paged NVFP4 index cache once to select blocks
//! for all verify rows. The context axis counts original tokens including
//! the group's final query, before pooling or grouping keys into blocks.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{KernelConfig, SweepCoords};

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
    /// Largest request count to profile.
    pub max_batch_size: u32,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct FusedBlockIndexerDecodeKernelInput {
    pub batch_size: u32,
    pub context_len: u32,
}

/// The official MSA v2 Q4KV4 indexer
/// (`profiling/runners/attention/fused_block_indexer_msa2.py`).
pub const MSA2_OFFICIAL: &str = "msa2_official_q4kv4";

/// Both registered backends (`persistent_tiles`, `msa2_official_q4kv4`) run
/// the official MSA v2 key: NVFP4 (E4M3 scale per 16) in 32-key (128-token)
/// pages, the BF16 index Q quantized inside the call, forced first + last 9
/// blocks.
pub(crate) fn validate_key(
    dtype: DType,
    page_size: u32,
    num_heads: u32,
    head_dim: u32,
    compress_ratio: u32,
    block_size: u32,
    top_k: u32,
    max_context_len: u32,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        (num_heads, head_dim, compress_ratio, block_size, top_k) == (16, 128, 4, 16, 128)
            && (1..=1_048_576).contains(&max_context_len),
        "fused block selection requires 16x128 heads, 4:1 pooling, 16-token blocks, top-128 \
         and at most 65536 blocks"
    );
    anyhow::ensure!(
        (dtype, page_size) == (DType::Nvfp4E2m1, 32),
        "fused block selection runs NVFP4 keys in 32-key pages (got {} in {page_size}-key pages)",
        dtype.as_str()
    );
    Ok(())
}

/// The longest context whose every block fits in the output: up to it the call
/// only enumerates block IDs, past it it selects. The grids of both kinds hold
/// both sides of that change in launch shape.
pub(crate) fn longest_enumerated_context(block_size: u32, top_k: u32) -> u32 {
    block_size * top_k
}

pub struct FusedBlockIndexerDecodeSpec;

impl KernelSpec for FusedBlockIndexerDecodeSpec {
    type Config = FusedBlockIndexerDecodeKernelConfig;
    type Input = FusedBlockIndexerDecodeKernelInput;
    const KIND: KernelKind = "fused_block_indexer_decode";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Rough);

    fn sweep_grid(c: &Self::Config) -> SweepGrid {
        let short = longest_enumerated_context(c.block_size, c.top_k);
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
            (1..=9).contains(&c.next_n) && c.max_batch_size.is_power_of_two(),
            "fused block selection decode takes one through nine rows per request and a \
             power-of-two batch bound"
        );
        validate_key(
            c.dtype,
            c.page_size,
            c.num_heads,
            c.head_dim,
            c.compress_ratio,
            c.block_size,
            c.top_k,
            c.max_context_len,
        )
    }

    /// The official indexer takes each verify row at its own causal position, so
    /// it cannot run a context shorter than the rows (the grid's context-1 cell).
    fn backend_runs(c: &Self::Config, backend: &'static str, spec: &ArgsPayload) -> bool {
        backend != MSA2_OFFICIAL
            || spec.fields()["context_len"]
                .as_u64()
                .is_some_and(|context| context >= u64::from(c.next_n))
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

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> FusedBlockIndexerDecodeKernelConfig {
        FusedBlockIndexerDecodeKernelConfig {
            backends: vec!["persistent_tiles", MSA2_OFFICIAL],
            gpu_name: "NVIDIA B200".into(),
            next_n: 8,
            num_heads: 16,
            head_dim: 128,
            compress_ratio: 4,
            block_size: 16,
            page_size: 32,
            top_k: 128,
            dtype: DType::Nvfp4E2m1,
            max_context_len: 32768,
            max_batch_size: 4,
        }
    }

    #[test]
    fn only_the_official_key_validates() {
        assert!(FusedBlockIndexerDecodeSpec::validate_config(&cfg()).is_ok());
        let mut c = cfg();
        c.dtype = DType::Mxfp4E2m1;
        c.page_size = 64;
        assert!(FusedBlockIndexerDecodeSpec::validate_config(&c).is_err());
        let mut c = cfg();
        c.next_n = 10;
        assert!(FusedBlockIndexerDecodeSpec::validate_config(&c).is_err());
    }

    #[test]
    fn grid_brackets_the_enumeration_switch_and_matches_python_fields() {
        let c = cfg();
        let grid = FusedBlockIndexerDecodeSpec::sweep_grid(&c);
        let axes = grid.axes();
        assert_eq!(axes[0], vec![1.0, 2.0, 4.0]);
        // Every block fits in the output up to 16 x 128 tokens.
        assert_eq!(
            axes[1],
            vec![1.0, 2048.0, 2049.0, 4096.0, 8192.0, 16384.0, 32768.0]
        );
        let specs = FusedBlockIndexerDecodeSpec::enumerate(&c, &grid, "persistent_tiles");
        assert_eq!(specs.len(), 21);
        assert_eq!(
            specs[0]
                .fields()
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            [
                "backend",
                "batch_size",
                "block_size",
                "compress_ratio",
                "context_len",
                "dtype",
                "head_dim",
                "next_n",
                "num_heads",
                "page_size",
                "top_k"
            ]
        );
    }

    #[test]
    fn official_msa2_skips_contexts_shorter_than_the_rows() {
        let c = cfg();
        let cells = FusedBlockIndexerDecodeSpec::enumerate(
            &c,
            &FusedBlockIndexerDecodeSpec::sweep_grid(&c),
            MSA2_OFFICIAL,
        );
        let runs = |backend| {
            cells
                .iter()
                .filter(|s| FusedBlockIndexerDecodeSpec::backend_runs(&c, backend, s))
                .count()
        };
        // Batch {1, 2, 4} x context {1, 2048, 2049, 4096, ..., 32768}: only context 1 is skipped.
        assert_eq!(runs("persistent_tiles"), cells.len());
        assert_eq!(runs(MSA2_OFFICIAL), cells.len() - 3);
    }
}
