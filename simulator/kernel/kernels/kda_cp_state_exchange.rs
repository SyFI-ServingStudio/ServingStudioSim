//! KDA context-parallel state exchange: the tree (Kogge-Stone) prefix scan of
//! the ranks' segment state maps `S -> S @ Q_r + B_r` (fp32 `[H, D, D]`) that
//! hands each rank of a context-parallel KDA layer the state its segment
//! starts from (Python `profiling/kernels/kda_cp_state_exchange.py`).
//!
//! One call per KDA layer and context-parallel chunk: `ceil(log2(num_gpus))`
//! rounds of peer-view writes of the running `(Q, B)` and two TF32 batched
//! GEMMs, then each rank's inclusive `B` to the next rank. The static config
//! is the group size, the head width and the map dtype; the one runtime axis
//! is the heads scanned (the cost scales with the bytes and the GEMM batch,
//! both linear in heads), cached with `Cache1DLinear` over 8..64 heads.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct KdaCpStateExchangeKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    /// Ranks of the context-parallel group, one segment each.
    pub num_gpus: u32,
    pub head_dim: Dim,
    /// Element type of the state maps (fp32).
    #[compute_dtype]
    pub dtype: DType,
}

#[derive(Clone, Debug, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct KdaCpStateExchangeKernelInput {
    /// KDA heads whose maps one call scans.
    pub num_heads: u32,
}

pub struct KdaCpStateExchangeSpec;

impl KernelSpec for KdaCpStateExchangeSpec {
    type Config = KdaCpStateExchangeKernelConfig;
    type Input = KdaCpStateExchangeKernelInput;

    const KIND: KernelKind = "kda_cp_state_exchange";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        anyhow::ensure!(config.num_gpus >= 2, "the state scan needs >= 2 ranks, got {}", config.num_gpus);
        Ok(())
    }

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![Axis::values([8, 16, 32, 64])])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_1d(|heads| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_gpus", config.num_gpus)
                .with("num_heads", heads as u32)
                .with("head_dim", config.head_dim.get())
                .with("dtype", config.dtype.as_str())
        })
    }
}

register_kernel!(KdaCpStateExchangeKernel, KdaCpStateExchangeSpec);

#[cfg(test)]
mod tests {
    use super::*;

    /// Payload fields must equal Python `KdaCpStateExchangeArgs` plus
    /// backend, with the heads ladder as the swept field (a missing or renamed
    /// field keys a row the profiler never writes).
    #[test]
    fn enumerate_emits_python_args_over_the_heads_ladder() {
        let config = KdaCpStateExchangeKernelConfig {
            backends: vec!["symm_mem_tree"],
            gpu_name: "NVIDIA B200".to_string(),
            num_gpus: 8,
            head_dim: 128.into(),
            dtype: DType::Fp32,
        };
        let grid = KdaCpStateExchangeSpec::sweep_grid(&config);
        let payloads = KdaCpStateExchangeSpec::enumerate(&config, &grid, "symm_mem_tree");
        let heads: Vec<_> = payloads
            .iter()
            .map(|payload| payload.fields()["num_heads"].clone())
            .collect();
        assert_eq!(heads, [8, 16, 32, 64].map(|h| serde_json::json!(h)));
        let mut names: Vec<&str> = payloads[0].fields().keys().map(String::as_str).collect();
        names.sort_unstable();
        assert_eq!(
            names,
            ["backend", "dtype", "head_dim", "num_gpus", "num_heads"]
        );
        assert_eq!(payloads[0].fields()["dtype"], serde_json::json!("fp32"));
        let input = KdaCpStateExchangeKernelInput { num_heads: 64 };
        assert_eq!(&*input.coords(), &[64.0]);
    }
}
