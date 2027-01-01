//! Decode scoring against pooled index keys: every decode or verify row of a request scores
//! the pools that end before its own. The top-k that follows is
//! [`dsa_persistent_topk_decode`](super::dsa_persistent_topk_decode).
//!
//! The grid is batches whose requests all have one prefix. A launch of unequal requests is
//! priced from several of those points: every request holds the same number of programs, so
//! all advance together until the shortest is done, and the rest go on as a smaller batch
//! ([`KernelSpec::price`]). Against the launches of a served verify step on B200 (2,870 steps,
//! 1 to 14 requests of 8 rows, 364 to 131,061 tokens) the median error is -6% to +9% at each
//! batch size; at 8 and 9 requests the mean prefix alone is 31% low and the longest 84% high.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, Coords, SweepGrid, MAX_PROFILE_ALLOCATION_BYTES};
use crate::{Dim, KernelConfig, LeafMetrics, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct DsaPooledLogitsDecodeKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    /// Query rows per request in one step.
    pub next_n: u32,
    pub num_heads: Dim,
    pub head_dim: Dim,
    /// Tokens one cached key stands for.
    pub pool_size: u32,
    #[compute_dtype]
    pub dtype: DType,
}

/// The requests of one launch: the tokens of each before this step's rows.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct DsaPooledLogitsDecodeRequests {
    pub prefix_lens: Vec<u32>,
}

impl SweepCoords for DsaPooledLogitsDecodeRequests {
    /// The uniform batch at the longest prefix.
    fn coords(&self) -> Coords {
        let longest = self.prefix_lens.iter().copied().max().unwrap_or(0);
        Coords::new([self.prefix_lens.len() as f64, f64::from(longest)])
    }

    fn coord_field_names() -> &'static [&'static str] {
        &["batch_size", "prefix_len"]
    }
}

/// The kernel changes at 64 rows: the axis holds the last batch below and the first at it.
fn batch_axis(next_n: u32) -> Vec<f64> {
    let mut batches = vec![1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256];
    batches.extend([(63 / next_n).max(1), 64u32.div_ceil(next_n)]);
    batches.sort_unstable();
    batches.dedup();
    Axis::values(batches)
}

const PREFIX_AXIS: [u32; 12] = [
    64, 1024, 4096, 8192, 16384, 32768, 65536, 98304, 131072, 262144, 524288, 1048576,
];

/// Bytes one cached token slot takes: an FP8 key and its FP32 scale.
fn slot_bytes(config: &DsaPooledLogitsDecodeKernelConfig) -> f64 {
    f64::from(config.head_dim.get() * config.dtype.size_bytes() + DType::Fp32.size_bytes())
}

pub struct DsaPooledLogitsDecodeSpec;

impl KernelSpec for DsaPooledLogitsDecodeSpec {
    type Config = DsaPooledLogitsDecodeKernelConfig;
    type Input = DsaPooledLogitsDecodeRequests;

    const KIND: KernelKind = "dsa_pooled_logits_decode";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![batch_axis(config.next_n), Axis::values(PREFIX_AXIS)])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache2DLinear(Extrapolation::Product)
    }

    /// With the prefixes in ascending order, request `i` of `n` costs what a uniform batch of
    /// the `n - i` unfinished requests takes from the prefix before its own to its own.
    fn price(
        _config: &Self::Config,
        input: &Self::Input,
        _coords: &Coords,
        point: &mut impl FnMut(&Coords) -> LeafMetrics,
    ) -> LeafMetrics {
        let mut prefixes = input.prefix_lens.clone();
        prefixes.sort_unstable();
        let mut total = LeafMetrics::ZERO;
        let mut done = None;
        for (finished, &prefix) in prefixes.iter().enumerate() {
            if done == Some(prefix) {
                continue;
            }
            let batch = (prefixes.len() - finished) as f64;
            total.add(point(&Coords::new([batch, f64::from(prefix)])));
            if let Some(done) = done {
                let mut before = point(&Coords::new([batch, f64::from(done)]));
                before.m.scale(-1.0);
                total.add(before);
            }
            done = Some(prefix);
        }
        total
    }

    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        let slot = slot_bytes(config);
        grid.expand_2d(|batch, prefix| batch * prefix * slot > MAX_PROFILE_ALLOCATION_BYTES)
    }

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        anyhow::ensure!(config.next_n > 0, "next_n must be positive");
        Ok(())
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_2d(|batch_size, prefix_len| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("batch_size", batch_size as u32)
                .with("prefix_len", prefix_len as u32)
                .with("next_n", config.next_n)
                .with("num_heads", config.num_heads.get())
                .with("head_dim", config.head_dim.get())
                .with("pool_size", config.pool_size)
                .with("dtype", config.dtype.as_str())
        })
    }
}

register_kernel!(DsaPooledLogitsDecodeKernel, DsaPooledLogitsDecodeSpec);

#[cfg(test)]
mod tests {
    use super::*;

    fn config(next_n: u32) -> DsaPooledLogitsDecodeKernelConfig {
        DsaPooledLogitsDecodeKernelConfig {
            backends: vec!["sglang_triton"],
            gpu_name: "NVIDIA B200".into(),
            next_n,
            num_heads: Dim::param("num_heads", 16),
            head_dim: Dim::param("head_dim", 128),
            pool_size: 4,
            dtype: DType::Fp8E4m3,
        }
    }

    #[test]
    fn grid_has_both_sides_of_the_kernel_switch_and_emits_the_python_args() {
        for (next_n, below, at) in [(1, 63.0, 64.0), (8, 7.0, 8.0), (5, 12.0, 13.0), (80, 1.0, 1.0)] {
            let batches = batch_axis(next_n);
            assert!(batches.contains(&below) && batches.contains(&at), "next_n {next_n}");
        }
        let cfg = config(8);
        let grid = DsaPooledLogitsDecodeSpec::sweep_grid(&cfg);
        let mask = DsaPooledLogitsDecodeSpec::infeasible_mask(&cfg, &grid);
        // Only 256 requests of 1M tokens do not fit.
        assert_eq!((mask.len(), mask.iter().filter(|&&cell| cell).count()), (204, 1));
        let specs = DsaPooledLogitsDecodeSpec::enumerate(&cfg, &grid, "sglang_triton");
        let names: Vec<&str> = specs[0].fields().keys().map(String::as_str).collect();
        assert_eq!(
            names,
            ["backend", "batch_size", "dtype", "head_dim", "next_n", "num_heads", "pool_size", "prefix_len"]
        );
    }

    /// With a uniform time of `2 + batch * prefix` the price is the fixed 2 and every
    /// request's own tokens, whatever the order; equal requests are one read of the grid.
    #[test]
    fn unequal_requests_cost_their_own_tokens_and_one_launch() {
        let price = |prefix_lens: &[u32]| {
            let input = DsaPooledLogitsDecodeRequests { prefix_lens: prefix_lens.to_vec() };
            let mut reads = 0;
            let leaf = DsaPooledLogitsDecodeSpec::price(&config(8), &input, &input.coords(), &mut |at| {
                reads += 1;
                let mut leaf = LeafMetrics::ZERO;
                leaf.m.time_ms = (2.0 + at[0] * at[1]) as f32;
                leaf
            });
            (leaf.m.time_ms, reads)
        };
        assert_eq!(price(&[30, 10, 20]), (62.0, 5));
        assert_eq!(price(&[10, 10, 10]), (32.0, 1));
        assert_eq!(price(&[7]), (9.0, 1));
    }
}
