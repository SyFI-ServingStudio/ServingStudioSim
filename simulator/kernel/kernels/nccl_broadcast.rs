//! One-root broadcast: rank 0 sends `message_size_bytes` to every other GPU of a
//! `num_gpus` group (`torch.distributed.broadcast` over NCCL, default algorithm).
//! Used where one owner hands a whole buffer to its peers, e.g. a
//! context-parallel chunk owner broadcasting a request's prefix KV.
//!
//! Same shape as `all_reduce`: comm cost is size-keyed (dtype is a fixed bf16
//! profiling field), the static config is `(num_gpus, fabric)`, and the one
//! runtime axis is the buffer's bytes, cached with `Cache1DLinear`. The byte
//! ladder spans 1 KiB .. 8 GiB in half-octave steps (2^k and 1.5·2^k): a
//! prefix KV of a 1M-token request is several GB, and the latency-to-bandwidth
//! bend in between is where linear interpolation over a doubling would err.
//! Past 8 GiB the last segment extends linearly, i.e. at the largest sizes'
//! incremental bandwidth.

use common::Fabric;
use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::SweepGrid;
use crate::{KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct NcclBroadcastKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    /// GPUs in the group including the root.
    pub num_gpus: u32,
    pub fabric: Fabric,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct NcclBroadcastKernelInput {
    /// The whole buffer the root sends; every other GPU receives all of it.
    pub message_size_bytes: u64,
}

pub struct NcclBroadcastSpec;

/// Smallest and largest profiled sizes, as powers of two (1 KiB, 8 GiB).
const MIN_LOG2: u32 = 10;
const MAX_LOG2: u32 = 33;

/// 2^k for k in MIN..=MAX, plus 1.5·2^k between each pair. `nccl_reduce`
/// profiles the same ladder.
pub(crate) fn byte_ladder() -> Vec<f64> {
    let mut sizes = Vec::new();
    for log2 in MIN_LOG2..=MAX_LOG2 {
        let size = (1u64 << log2) as f64;
        sizes.push(size);
        if log2 < MAX_LOG2 {
            sizes.push(size * 1.5);
        }
    }
    sizes
}

impl KernelSpec for NcclBroadcastSpec {
    type Config = NcclBroadcastKernelConfig;
    type Input = NcclBroadcastKernelInput;

    const KIND: KernelKind = "nccl_broadcast";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::HeldOut);

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        anyhow::ensure!(config.num_gpus >= 2, "broadcast needs >= 2 GPUs, got {}", config.num_gpus);
        Ok(())
    }

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![byte_ladder()])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_1d(|message_size| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_gpus", config.num_gpus)
                .with("message_size_bytes", message_size as u64)
                // Fixed profiling dtype: comm is size-keyed.
                .with("dtype", DType::Bf16.as_str())
                .with("fabric", config.fabric.as_str())
        })
    }
}

register_kernel!(NcclBroadcastKernel, NcclBroadcastSpec);

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> NcclBroadcastKernelConfig {
        NcclBroadcastKernelConfig {
            backends: vec!["nccl"],
            gpu_name: "NVIDIA B200".to_string(),
            num_gpus: 8,
            fabric: Fabric::Nvlink,
        }
    }

    /// The ladder must reach a 1M-token prefix KV (~6 GB) without
    /// extrapolating, and every point must be a whole byte count the runner
    /// profiles exactly (a fractional size would key a different row).
    #[test]
    fn ladder_spans_1kib_to_8gib_in_whole_bytes() {
        let ladder = byte_ladder();
        assert_eq!(ladder.first(), Some(&1024.0));
        assert_eq!(ladder.last(), Some(&((1u64 << 33) as f64)));
        assert_eq!(ladder.len(), 47);
        assert!(ladder.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(ladder.iter().all(|size| size.fract() == 0.0));
    }

    /// Payload fields must equal Python `NcclBroadcastArgs` plus backend, and
    /// sizes past u32 must survive as exact u64.
    #[test]
    fn enumerate_emits_python_args_with_u64_sizes() {
        let config = cfg();
        let grid = NcclBroadcastSpec::sweep_grid(&config);
        let payloads = NcclBroadcastSpec::enumerate(&config, &grid, "nccl");
        assert_eq!(payloads.len(), 47);
        let last = payloads.last().unwrap().fields();
        let mut names: Vec<&str> = last.keys().map(String::as_str).collect();
        names.sort_unstable();
        assert_eq!(
            names,
            [
                "backend",
                "dtype",
                "fabric",
                "message_size_bytes",
                "num_gpus"
            ]
        );
        assert_eq!(last["message_size_bytes"], serde_json::json!(1u64 << 33));
        assert_eq!(last["fabric"], serde_json::json!("nvlink"));
        let input = NcclBroadcastKernelInput {
            message_size_bytes: 3 << 30,
        };
        assert_eq!(&*input.coords(), &[(3u64 << 30) as f64]);
    }
}
