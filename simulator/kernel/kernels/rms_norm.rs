//! RMSNorm kernel: one cached perf model per `(hidden, dtype)` config.
//!
//! Everything generic (build / eval / the `Probe` impl /
//! for-backend loops) lives in `kernels::engine::Kernel<S>`. This file declares the
//! RMSNorm-specific Config / Input, the `KIND` wire string, and the
//! `enumerate` body that lifts (config, sweep coord, backend) to the on-wire
//! `ArgsPayload`. The Python `RmsNormArgs` dataclass owns the schema.
//!
//! Shape split (L1 design §8.1): static config is `(hidden, dtype)`; the token
//! count `m` is the runtime sweep axis (`Cache1DLinear`, single token axis).

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind, INDEX_32BIT_ELEMENTS};
use crate::cache::CacheKind;
use crate::kernels::engine::{KernelSpec, OffGrid, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct RmsNormKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub hidden: Dim,
    #[compute_dtype]
    pub dtype: DType,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct RmsNormKernelInput {
    pub m: u32,
}

pub struct RmsNormSpec;

impl KernelSpec for RmsNormSpec {
    type Config = RmsNormKernelConfig;
    type Input = RmsNormKernelInput;

    const KIND: KernelKind = "rms_norm";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::ByInput(Self::off_grid);

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![Axis::token_axis()])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    /// Input plus output of a launch.
    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        grid.too_large_to_profile(|cell| {
            cell[0] * f64::from(2 * config.hidden.get() * config.dtype.size_bytes())
        })
    }

    /// `vllm_cuda` indexes elements in 32 bits: its output is wrong at 2^32
    /// (4096 x 1,048,576) and right at 3.8e9 (3584 x 1,048,576), B200.
    /// `flashinfer` runs 2^31 elements (4096 x 524,288, 2048 x 1,048,576) and
    /// reads an illegal address at 3.2e9 (6144 x 524,288), B200.
    fn backend_runs(_config: &Self::Config, backend: &'static str, spec: &ArgsPayload) -> bool {
        let elements = spec.uint("m") * spec.uint("hidden");
        match backend {
            "vllm_cuda" => elements < INDEX_32BIT_ELEMENTS,
            "flashinfer" => elements <= INDEX_32BIT_ELEMENTS / 2,
            _ => true,
        }
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_1d(|m| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("m", m as u32)
                .with("hidden", config.hidden.get())
                .with("dtype", config.dtype.as_str())
        })
    }
}

impl RmsNormSpec {
    /// Below the grid the norm is launch-bound: it costs the smallest point.
    /// Above it the cache extrapolates.
    fn off_grid(
        _config: &<Self as KernelSpec>::Config,
        grid: &SweepGrid,
        input: &<Self as KernelSpec>::Input,
        _backend: &'static str,
    ) -> OffGrid<<Self as KernelSpec>::Input> {
        if f64::from(input.m) < grid.axes()[0][0] {
            OffGrid::Edge
        } else {
            OffGrid::Trend
        }
    }
}

register_kernel!(RmsNormKernel, RmsNormSpec);

#[cfg(test)]
mod tests {
    use super::{RmsNormKernelConfig, RmsNormKernelInput, RmsNormSpec};
    use crate::bridge::DType;
    use crate::kernels::engine::{KernelConfig, KernelSpec};
    use crate::SweepCoords;
    use serde_json::Value;

    #[test]
    fn config_identity_includes_backend_and_shape() {
        let cfg = RmsNormKernelConfig {
            backends: vec!["flashinfer"],
            gpu_name: "H100".to_string(),
            hidden: 4096.into(),
            dtype: DType::Fp16,
        };
        assert_eq!(cfg.backends, vec!["flashinfer"]);
        assert_eq!(cfg.hidden, 4096);
        assert_eq!(cfg.dtype, DType::Fp16);
    }

    #[test]
    fn describe_config_renders_tidy_field_list() {
        let cfg = RmsNormKernelConfig {
            backends: vec!["flashinfer"],
            gpu_name: "H100".to_string(),
            hidden: 8192.into(),
            dtype: DType::Bf16,
        };
        assert_eq!(
            cfg.describe_config(),
            serde_json::json!({
                "backends": ["flashinfer"], "gpu_name": "H100",
                "hidden": {"value": 8192, "expression": null, "bindings": {}},
                "dtype": "bf16",
            })
        );

        let multi = RmsNormKernelConfig {
            backends: vec!["flashinfer", "triton"],
            gpu_name: "H100".to_string(),
            hidden: 8192.into(),
            dtype: DType::Bf16,
        };
        assert_eq!(
            multi.describe_config(),
            serde_json::json!({
                "backends": ["flashinfer", "triton"], "gpu_name": "H100",
                "hidden": {"value": 8192, "expression": null, "bindings": {}},
                "dtype": "bf16",
            })
        );
    }

    #[test]
    fn input_sweep_coords_flatten_m_field() {
        let input = RmsNormKernelInput { m: 1024 };
        assert_eq!(&*input.coords(), &[1024.0]);
    }

    #[test]
    fn enumerate_emits_payload_with_all_wire_fields() {
        let cfg = RmsNormKernelConfig {
            backends: vec!["flashinfer"],
            gpu_name: "H100".to_string(),
            hidden: 4096.into(),
            dtype: DType::Bf16,
        };
        let grid = RmsNormSpec::sweep_grid(&cfg);
        let payloads = RmsNormSpec::enumerate(&cfg, &grid, "flashinfer");

        assert!(
            !payloads.is_empty(),
            "token sweep axis must yield at least one point"
        );
        let first = &payloads[0];
        let fields = first.fields();

        // Wire schema: { backend, m, hidden, dtype } — must stay aligned with
        // Python RmsNormArgs in profiling/kernels/rms_norm.py.
        assert_eq!(fields.len(), 4);
        assert_eq!(fields.get("backend"), Some(&Value::from("flashinfer")));
        assert_eq!(fields.get("hidden"), Some(&Value::from(4096_u32)));
        assert_eq!(fields.get("dtype"), Some(&Value::from("bf16")));
        assert!(fields.get("m").and_then(Value::as_u64).is_some());
        assert_eq!(first.backend(), Some("flashinfer"));
    }

    #[test]
    fn below_the_grid_costs_the_smallest_point() {
        use crate::kernels::engine::OffGrid;
        let cfg = RmsNormKernelConfig {
            backends: vec!["flashinfer"],
            gpu_name: "B200".to_string(),
            hidden: 4096.into(),
            dtype: DType::Bf16,
        };
        let off_grid = |m| RmsNormSpec::off_grid(&cfg, &RmsNormSpec::sweep_grid(&cfg), &RmsNormKernelInput { m }, "flashinfer");
        assert!(matches!(off_grid(1), OffGrid::Edge));
        assert!(matches!(off_grid(1 << 20), OffGrid::Trend));
    }
}
