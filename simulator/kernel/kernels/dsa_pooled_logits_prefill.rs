//! Prefill scoring against pooled index keys: each new token of one sequence scores the
//! pools that end before its own, over the cached prefix and the chunk.
//!
//! The framework cuts the rows into launches whose scores fit its budget, and the profiled
//! time is all of them. A step that prefills several sequences is one input per sequence.
//! The top-k that follows is [`logits_topk_by_width`](super::logits_topk_by_width).

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{KernelSpec, OffGrid, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct DsaPooledLogitsPrefillKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub num_heads: Dim,
    pub head_dim: Dim,
    /// Tokens one cached key stands for.
    pub pool_size: u32,
    #[compute_dtype]
    pub dtype: DType,
}

#[derive(Clone, Debug, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct DsaPooledLogitsPrefillKernelInput {
    /// New tokens of the sequence in this step.
    pub num_queries: u32,
    /// Tokens of the sequence already cached.
    pub prefix_len: u32,
}

/// From this many rows on, the framework scores with a kernel that shares key tiles across rows.
pub const SHARED_KEY_TILES_MIN_ROWS: u32 = 64;

/// Both sides of [`SHARED_KEY_TILES_MIN_ROWS`] are measured. Without a prefix the work grows with the square of the
/// rows, so the points from 256 on are at most 1.5x apart.
const QUERIES_AXIS: [u32; 17] = [
    1, 16, 63, 64, 128, 256, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384,
];
const PREFIX_AXIS: [u32; 11] = [
    0, 1024, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576,
];

pub struct DsaPooledLogitsPrefillSpec;

impl KernelSpec for DsaPooledLogitsPrefillSpec {
    type Config = DsaPooledLogitsPrefillKernelConfig;
    type Input = DsaPooledLogitsPrefillKernelInput;

    const KIND: KernelKind = "dsa_pooled_logits_prefill";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::ByInput(Self::off_grid);

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![Axis::values(QUERIES_AXIS), Axis::values(PREFIX_AXIS)])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache2DLinear(Extrapolation::Product)
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_2d(|num_queries, prefix_len| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_queries", num_queries as u32)
                .with("prefix_len", prefix_len as u32)
                .with("num_heads", config.num_heads.get())
                .with("head_dim", config.head_dim.get())
                .with("pool_size", config.pool_size)
                .with("dtype", config.dtype.as_str())
        })
    }
}

impl DsaPooledLogitsPrefillSpec {
    /// A chunk past the grid runs as consecutive chunks of the longest measured one, each
    /// with the tokens before it as prefix.
    fn off_grid(
        _config: &<Self as KernelSpec>::Config,
        _grid: &SweepGrid,
        input: &<Self as KernelSpec>::Input,
        _backend: &'static str,
    ) -> OffGrid<<Self as KernelSpec>::Input> {
        let longest = QUERIES_AXIS[QUERIES_AXIS.len() - 1];
        if input.num_queries <= longest {
            return OffGrid::Trend;
        }
        let pieces = (0..input.num_queries)
            .step_by(longest as usize)
            .map(|done| DsaPooledLogitsPrefillKernelInput {
                num_queries: (input.num_queries - done).min(longest),
                prefix_len: input.prefix_len + done,
            })
            .collect();
        OffGrid::Launches(pieces)
    }
}

register_kernel!(DsaPooledLogitsPrefillKernel, DsaPooledLogitsPrefillSpec);

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> DsaPooledLogitsPrefillKernelConfig {
        DsaPooledLogitsPrefillKernelConfig {
            backends: vec!["sglang_triton"],
            gpu_name: "NVIDIA B200".into(),
            num_heads: Dim::param("num_heads", 16),
            head_dim: Dim::param("head_dim", 128),
            pool_size: 4,
            dtype: DType::Fp8E4m3,
        }
    }

    #[test]
    fn enumerate_emits_the_python_args() {
        let cfg = config();
        let grid = DsaPooledLogitsPrefillSpec::sweep_grid(&cfg);
        let specs = DsaPooledLogitsPrefillSpec::enumerate(&cfg, &grid, "sglang_triton");
        assert_eq!(specs.len(), 187);
        let names: Vec<&str> = specs[0].fields().keys().map(String::as_str).collect();
        assert_eq!(
            names,
            ["backend", "dtype", "head_dim", "num_heads", "num_queries", "pool_size", "prefix_len"]
        );
    }

    #[test]
    fn long_chunks_split_with_growing_prefix() {
        let cfg = config();
        let grid = DsaPooledLogitsPrefillSpec::sweep_grid(&cfg);
        let input = DsaPooledLogitsPrefillKernelInput { num_queries: 20000, prefix_len: 100 };
        let OffGrid::Launches(pieces) =
            DsaPooledLogitsPrefillSpec::off_grid(&cfg, &grid, &input, "sglang_triton")
        else {
            panic!("expected launches");
        };
        let got: Vec<_> = pieces.iter().map(|p| (p.num_queries, p.prefix_len)).collect();
        assert_eq!(got, [(16384, 100), (3616, 16484)]);
    }
}
