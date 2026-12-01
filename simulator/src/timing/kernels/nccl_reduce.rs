//! One-root sum-reduce: every GPU of a `num_gpus` group sends
//! `message_size_bytes` and rank 0 receives the elementwise sum
//! (`torch.distributed.reduce`, `ReduceOp.SUM`, over NCCL, default algorithm).
//! The mirror of [`nccl_broadcast`](super::nccl_broadcast): used where peers
//! hand partial sums back to one owner, e.g. a KDA tensor-parallel group
//! returning a single owner's chunk output.
//!
//! Same shape as `nccl_broadcast`: size-keyed (bf16 profiling dtype, the sum
//! in bf16), static config `(num_gpus, fabric)`, one runtime axis (the
//! buffer's bytes) cached with `Cache1DLinear` over the same 1 KiB .. 8 GiB
//! half-octave ladder; past 8 GiB the last segment extends linearly.

use crate::common::Fabric;
use crate::timing::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::timing::cache::CacheKind;
use crate::timing::kernels::engine::{register_kernel, KernelSpec};
use crate::timing::sweep::SweepGrid;
use crate::timing::{KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct NcclReduceKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    /// GPUs in the group including the root.
    pub num_gpus: u32,
    pub fabric: Fabric,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct NcclReduceKernelInput {
    /// Every GPU's buffer; the root receives the elementwise sum.
    pub message_size_bytes: u64,
}

pub struct NcclReduceSpec;

/// Smallest and largest profiled sizes, as powers of two (1 KiB, 8 GiB).
const MIN_LOG2: u32 = 10;
const MAX_LOG2: u32 = 33;

/// 2^k for k in MIN..=MAX, plus 1.5·2^k between each pair.
fn byte_ladder() -> Vec<f64> {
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

impl KernelSpec for NcclReduceSpec {
    type Config = NcclReduceKernelConfig;
    type Input = NcclReduceKernelInput;

    const KIND: KernelKind = "nccl_reduce";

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
        assert!(config.num_gpus >= 2, "reduce needs >= 2 GPUs");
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

register_kernel!(NcclReduceKernel, NcclReduceSpec);

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> NcclReduceKernelConfig {
        NcclReduceKernelConfig {
            backends: vec!["nccl"],
            gpu_name: "NVIDIA B200".to_string(),
            num_gpus: 8,
            fabric: Fabric::Nvlink,
        }
    }

    /// The ladder is `nccl_broadcast`'s, and every point must be a whole byte
    /// count the runner profiles exactly (a fractional size would key a
    /// different row).
    #[test]
    fn ladder_spans_1kib_to_8gib_in_whole_bytes() {
        let ladder = byte_ladder();
        assert_eq!(ladder.first(), Some(&1024.0));
        assert_eq!(ladder.last(), Some(&((1u64 << 33) as f64)));
        assert_eq!(ladder.len(), 47);
        assert!(ladder.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(ladder.iter().all(|size| size.fract() == 0.0));
    }

    /// Payload fields must equal Python `NcclReduceArgs` plus backend, and
    /// sizes past u32 must survive as exact u64.
    #[test]
    fn enumerate_emits_python_args_with_u64_sizes() {
        let config = cfg();
        let grid = NcclReduceSpec::sweep_grid(&config);
        let payloads = NcclReduceSpec::enumerate(&config, &grid, "nccl");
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
        let input = NcclReduceKernelInput {
            message_size_bytes: 3 << 30,
        };
        assert_eq!(&*input.coords(), &[(3u64 << 30) as f64]);
    }
}
