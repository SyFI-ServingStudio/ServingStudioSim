//! FlashInfer TRT-LLM standalone all-reduce used by vLLM's TP boundaries.
//!
//! This is shape-keyed rather than byte-keyed: vLLM passes a contiguous
//! `[num_tokens, hidden_dim]` tensor and changes the PDL completion policy at
//! 16 tokens. The generic `all_reduce` kind cannot represent either property.
//!
//! The `flashinfer_mnnvl` backend (FlashInfer >= 0.6.18 MNNVL all-reduce, the
//! vLLM `auto` choice on B200) switches from one-shot to two-shot inside the
//! call once `num_tokens * hidden_dim * num_gpus * elem_size` exceeds 1 MiB, so
//! its grid carries the last one-shot and the first two-shot token count.
//!
//! A call runs in a workspace the engine allocates beforehand, so the grid ends
//! at the most tokens that workspace holds (`fused_token_limit`). How large it
//! is, and what runs above it, is the engine's choice (`op::FusedAllReduceLimit`).
//! A query above it follows the table's trend, flagged `EXTRAPOLATED`.

use common::gpu::nvl_domain_size;
use common::Fabric;
use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct AllReduceFusionKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub num_gpus: u32,
    pub hidden_dim: u32,
    #[compute_dtype]
    pub dtype: DType,
    pub fabric: Fabric,
    /// The most tokens one call takes: what the engine's workspace holds.
    pub fused_token_limit: u32,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct AllReduceFusionKernelInput {
    pub num_tokens: u32,
}

pub struct AllReduceFusionSpec;

/// The TPs a FlashInfer fused all-reduce backend's runner measures:
/// `SUPPORTED_TP_SIZES` in
/// `profiling/runners/comm/flashinfer_trtllm.py` (both fused kinds) and the
/// keys of `SM100_MAX_SIZE_MB` in `flashinfer_mnnvl.py`. A test reads both.
fn runner_tp_sizes(backend: &str) -> &'static [u32] {
    match backend {
        "flashinfer_trtllm" => &[2, 4, 8],
        // TP16 spans GB200 trays over MNNVL in a multi-node job.
        "flashinfer_mnnvl" => &[2, 4, 8, 16],
        other => panic!("{other} is not a FlashInfer fused all-reduce backend"),
    }
}

/// [`runner_tp_sizes`] on `gpu_name`: a TP past one node's eight GPUs is
/// multi-node MNNVL, which needs an NVLink domain that holds the whole group
/// (GB200 NVL72); a B200 NVL8 node pair is two NVLink domains joined by
/// InfiniBand, so its TP16 is refused as on one node.
fn gpu_tp_sizes(backend: &str, gpu_name: &str) -> Vec<u32> {
    let domain = nvl_domain_size(gpu_name).unwrap_or(0);
    runner_tp_sizes(backend)
        .iter()
        .copied()
        .filter(|&tp| tp <= 8 || tp <= domain)
        .collect()
}

/// Why a FlashInfer fused all-reduce with `backends` has no rows over
/// `num_gpus` GPUs of `gpu_name`, if so: a backend's runner does not measure
/// that TP there.
pub fn unmeasured_tp(backends: &[&str], gpu_name: &str, num_gpus: u32) -> Option<String> {
    backends
        .iter()
        .map(|backend| (backend, gpu_tp_sizes(backend, gpu_name)))
        .find(|(_, sizes)| !sizes.contains(&num_gpus))
        .map(|(backend, sizes)| {
            format!("the {backend} fused all-reduce is measured at TP {sizes:?}, not {num_gpus}")
        })
}

impl AllReduceFusionSpec {
    /// Largest token count for which the MNNVL backend runs one-shot.
    pub fn mnnvl_max_oneshot_tokens(config: &AllReduceFusionKernelConfig) -> u32 {
        mnnvl_max_oneshot_tokens(config.hidden_dim, config.num_gpus, config.dtype)
    }
}

/// FlashInfer `MNNVL_ONE_SHOT_THRESHOLD` (`trtllm_mnnvl_ar.py`): one-shot
/// iff the all-gathered payload `T * H * N * elem` is at most 1 MiB.
const MNNVL_ONE_SHOT_BYTES: u64 = 1024 * 1024;

/// Largest token count for which an MNNVL call (standalone or fused with
/// residual + RMSNorm, which share the AUTO rule) runs one-shot.
pub(crate) fn mnnvl_max_oneshot_tokens(hidden_dim: u32, num_gpus: u32, dtype: DType) -> u32 {
    let bytes_per_token = u64::from(hidden_dim) * u64::from(num_gpus) * dtype.size_bytes() as u64;
    (MNNVL_ONE_SHOT_BYTES / bytes_per_token) as u32
}

/// Rows per rank (`num_tokens / num_gpus`) of the `flashinfer_mnnvl_unbudgeted_*`
/// grid: 16..256, a power-of-two ladder above the MNNVL budget at 8 GPUs
/// (1..16 MiB at hidden 4096). Larger calls are extrapolated by the cache.
pub const UNBUDGETED_ROWS_PER_RANK: [u32; 5] = [16, 32, 64, 128, 256];

fn is_unbudgeted(backend: &str) -> bool {
    backend.starts_with("flashinfer_mnnvl_unbudgeted")
}

impl KernelSpec for AllReduceFusionSpec {
    type Config = AllReduceFusionKernelConfig;
    type Input = AllReduceFusionKernelInput;

    const KIND: KernelKind = "all_reduce_fusion";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Rough);

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        anyhow::ensure!(config.num_gpus >= 2 && config.hidden_dim > 0, "a fused all-reduce needs at least 2 GPUs and a positive hidden_dim");
        Ok(())
    }

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        if !config.backends.is_empty() && config.backends.iter().all(|b| is_unbudgeted(b)) {
            return SweepGrid::new(vec![Axis::values(
                UNBUDGETED_ROWS_PER_RANK.map(|rows| rows * config.num_gpus),
            )]);
        }
        let mut boundaries = vec![config.fused_token_limit];
        // Only MNNVL has the in-call one-shot/two-shot switch; keeping it off
        // the trtllm grid avoids resampling that backend's existing rows.
        if config.backends.contains(&"flashinfer_mnnvl") {
            let last_oneshot = Self::mnnvl_max_oneshot_tokens(config);
            if last_oneshot > 0 {
                boundaries.extend([last_oneshot, last_oneshot + 1]);
            }
        }
        let mut tokens = Axis::chain([
            Axis::values([1, 2, 4, 8, 16, 17]),
            Axis::token_axis(),
            Axis::values(boundaries),
        ]);
        tokens.retain(|num_tokens| *num_tokens <= f64::from(config.fused_token_limit));
        tokens.sort_by(f64::total_cmp);
        SweepGrid::new(vec![tokens])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_1d(|num_tokens| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_gpus", config.num_gpus)
                .with("num_tokens", num_tokens as u32)
                .with("hidden_dim", config.hidden_dim)
                .with("dtype", config.dtype.as_str())
                .with("fabric", config.fabric.as_str())
        })
    }
}

register_kernel!(AllReduceFusionKernel, AllReduceFusionSpec);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::engine::{KernelConfig, KernelSpec};
    use crate::SweepCoords;
    use serde_json::Value;

    fn config(num_gpus: u32) -> AllReduceFusionKernelConfig {
        AllReduceFusionKernelConfig {
            backends: vec!["flashinfer_trtllm"],
            gpu_name: "NVIDIA B200".to_string(),
            num_gpus,
            hidden_dim: 6144,
            dtype: DType::Bf16,
            fabric: Fabric::Nvlink,
            fused_token_limit: if num_gpus == 8 { 85 } else { 2730 },
        }
    }

    /// Catches the unbudgeted MNNVL grid drifting off the measured ladder
    /// (16..256 rows per rank), which would send `--no-gpu` runs to profiling.
    #[test]
    fn the_unbudgeted_grid_is_the_measured_rows_per_rank_ladder() {
        let unbudgeted = AllReduceFusionKernelConfig {
            backends: vec!["flashinfer_mnnvl_unbudgeted_twoshot"],
            hidden_dim: 4096,
            fused_token_limit: 2048,
            ..config(8)
        };
        assert_eq!(
            AllReduceFusionSpec::sweep_grid(&unbudgeted).axes()[0],
            vec![128.0, 256.0, 512.0, 1024.0, 2048.0]
        );
        let four = AllReduceFusionKernelConfig {
            num_gpus: 4,
            ..unbudgeted
        };
        assert_eq!(
            AllReduceFusionSpec::sweep_grid(&four).axes()[0],
            vec![64.0, 128.0, 256.0, 512.0, 1024.0]
        );
    }

    #[test]
    fn config_and_input_identity_are_explicit() {
        let config = config(4);
        assert_eq!(config.compute_dtype(), Some(DType::Bf16));
        assert_eq!(config.backends(), &["flashinfer_trtllm"]);
        assert_eq!(config.describe_config()["hidden_dim"], 6144);
        let input = AllReduceFusionKernelInput { num_tokens: 8 };
        assert_eq!(&*input.coords(), &[8.0]);
        assert_eq!(
            AllReduceFusionKernelInput::coord_field_names(),
            &["num_tokens"]
        );
    }

    /// The TPs this module models are the ones the runners measure, read from
    /// the runners themselves.
    #[test]
    fn the_runners_measure_the_tps_modeled_here() {
        use pyo3::prelude::*;
        use std::collections::BTreeMap;
        Python::with_gil(|py| {
            // The repository root, where `profiling` lives.
            py.import("sys")
                .unwrap()
                .getattr("path")
                .unwrap()
                .call_method1("insert", (0, concat!(env!("CARGO_MANIFEST_DIR"), "/../..")))
                .unwrap();
            let trtllm = PyModule::import(py, "profiling.runners.comm.flashinfer_trtllm").unwrap();
            let sorted = py.import("builtins").unwrap().getattr("sorted").unwrap();
            let tps: Vec<u32> = sorted
                .call1((trtllm.getattr("SUPPORTED_TP_SIZES").unwrap(),))
                .unwrap()
                .extract()
                .unwrap();
            assert_eq!(tps, runner_tp_sizes("flashinfer_trtllm"));
            let mnnvl = PyModule::import(py, "profiling.runners.comm.flashinfer_mnnvl").unwrap();
            for table in ["SM100_MAX_SIZE_MB", "SM103_MAX_SIZE_MB"] {
                let budget: BTreeMap<u32, f64> = mnnvl.getattr(table).unwrap().extract().unwrap();
                assert_eq!(
                    budget.into_keys().collect::<Vec<_>>(),
                    runner_tp_sizes("flashinfer_mnnvl"),
                    "{table}"
                );
            }
        });
    }

    #[test]
    fn a_tp_no_runner_measures_is_named_with_the_measured_ones() {
        let unmeasured = |backend, gpu, tp| unmeasured_tp(&[backend], gpu, tp);
        assert_eq!(unmeasured("flashinfer_trtllm", "NVIDIA B200", 8), None);
        // Only the MNNVL runner spans nodes, and only within one NVLink domain.
        assert_eq!(unmeasured("flashinfer_mnnvl", "NVIDIA GB200", 16), None);
        assert!(unmeasured("flashinfer_mnnvl", "NVIDIA B200", 16)
            .unwrap()
            .contains("measured at TP [2, 4, 8], not 16"));
        assert!(unmeasured("flashinfer_trtllm", "NVIDIA B200", 16).is_some());
        assert!(unmeasured("flashinfer_mnnvl", "NVIDIA B200", 1).is_some());
    }

    #[test]
    fn sweep_keeps_completion_boundary_and_ends_at_the_limit() {
        let tp4 = AllReduceFusionSpec::sweep_grid(&config(4));
        assert!(tp4.axes()[0].contains(&16.0));
        assert!(tp4.axes()[0].contains(&17.0));
        assert_eq!(tp4.axes()[0].last(), Some(&2730.0));

        let tp8 = AllReduceFusionSpec::sweep_grid(&config(8));
        assert_eq!(tp8.axes()[0].last(), Some(&85.0));
    }

    fn mnnvl_config(num_gpus: u32) -> AllReduceFusionKernelConfig {
        AllReduceFusionKernelConfig {
            backends: vec!["flashinfer_mnnvl"],
            hidden_dim: 4096,
            fused_token_limit: if num_gpus == 8 { 128 } else { 4096 },
            ..config(num_gpus)
        }
    }

    #[test]
    fn trtllm_grid_has_no_mnnvl_strategy_points() {
        let tp4 = AllReduceFusionSpec::sweep_grid(&config(4));
        assert!(!tp4.axes()[0].contains(&21.0));
        assert!(!tp4.axes()[0].contains(&22.0));
    }

    #[test]
    fn mnnvl_sweep_brackets_oneshot_switch_and_stops_at_cap() {
        let config = mnnvl_config(4);
        assert_eq!(AllReduceFusionSpec::mnnvl_max_oneshot_tokens(&config), 32);

        let grid = AllReduceFusionSpec::sweep_grid(&config);
        let tokens = &grid.axes()[0];
        for t in [16.0, 17.0, 32.0, 33.0] {
            assert!(tokens.contains(&t), "missing {t}");
        }
        assert_eq!(tokens.last(), Some(&4096.0));
        assert!(tokens.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(tokens.len(), 41);

        let tp8 = AllReduceFusionSpec::sweep_grid(&mnnvl_config(8));
        assert!(tp8.axes()[0].contains(&16.0) && tp8.axes()[0].contains(&17.0));
        assert_eq!(tp8.axes()[0].last(), Some(&128.0));
    }

    /// DeepSeek-V4.1-Flash TP4 (H=5120): the switch lands off the power-of-two
    /// grid (25/26) and the cap (3276) is not a token-axis point.
    #[test]
    fn mnnvl_sweep_at_hidden_5120_brackets_switch_and_cap() {
        let config = AllReduceFusionKernelConfig {
            hidden_dim: 5120,
            fused_token_limit: 3276,
            ..mnnvl_config(4)
        };
        assert_eq!(AllReduceFusionSpec::mnnvl_max_oneshot_tokens(&config), 25);

        let grid = AllReduceFusionSpec::sweep_grid(&config);
        let tokens = &grid.axes()[0];
        for t in [16.0, 17.0, 25.0, 26.0, 3200.0, 3276.0] {
            assert!(tokens.contains(&t), "missing {t}");
        }
        assert_eq!(tokens.last(), Some(&3276.0));
        assert!(tokens.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(tokens.len(), 36);
    }

    #[test]
    fn mnnvl_enumerate_matches_python_schema() {
        let config = mnnvl_config(4);
        let grid = AllReduceFusionSpec::sweep_grid(&config);
        let payloads = AllReduceFusionSpec::enumerate(&config, &grid, "flashinfer_mnnvl");
        assert_eq!(payloads.len(), grid.axes()[0].len());
        let fields = payloads[0].fields();
        assert_eq!(fields.len(), 6);
        assert_eq!(
            fields.get("backend"),
            Some(&Value::from("flashinfer_mnnvl"))
        );
        assert_eq!(fields.get("hidden_dim"), Some(&Value::from(4096_u32)));
        assert_eq!(fields.get("fabric"), Some(&Value::from("nvlink")));
    }

    #[test]
    fn enumerate_matches_python_schema() {
        let config = config(4);
        let grid = AllReduceFusionSpec::sweep_grid(&config);
        let payloads = AllReduceFusionSpec::enumerate(&config, &grid, "flashinfer_trtllm");
        let fields = payloads[0].fields();

        assert_eq!(fields.len(), 6);
        assert_eq!(
            fields.get("backend"),
            Some(&Value::from("flashinfer_trtllm"))
        );
        assert_eq!(fields.get("num_gpus"), Some(&Value::from(4_u32)));
        assert_eq!(fields.get("num_tokens"), Some(&Value::from(1_u32)));
        assert_eq!(fields.get("hidden_dim"), Some(&Value::from(6144_u32)));
        assert_eq!(fields.get("dtype"), Some(&Value::from("bf16")));
        assert_eq!(fields.get("fabric"), Some(&Value::from("nvlink")));
    }
}
