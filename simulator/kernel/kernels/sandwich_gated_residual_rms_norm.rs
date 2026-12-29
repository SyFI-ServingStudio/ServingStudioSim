//! Fused sandwich gated residual-update RMSNorm kernel: one cached perf model
//! per `(hidden, dtype, residual_dtype, has_shared)` config.
//!
//! One Triton launch per sublayer boundary on token-sharded rows (`m`):
//! optional shared-branch RMSNorm + add, post-RMSNorm in fp32, per-channel
//! gated residual update (`branch_coef * branch + residual_coef * residual`),
//! and next-sublayer pre-RMSNorm into `dtype`. `m` is the runtime 1D linear
//! interpolation axis.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct SandwichGatedResidualRmsNormKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub hidden: Dim,
    #[compute_dtype]
    pub dtype: DType,
    pub residual_dtype: DType,
    pub has_shared: bool,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct SandwichGatedResidualRmsNormKernelInput {
    pub m: u32,
}

pub struct SandwichGatedResidualRmsNormSpec;

impl KernelSpec for SandwichGatedResidualRmsNormSpec {
    type Config = SandwichGatedResidualRmsNormKernelConfig;
    type Input = SandwichGatedResidualRmsNormKernelInput;

    const KIND: KernelKind = "sandwich_gated_residual_rms_norm";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::HeldOut);

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![Axis::chain([Axis::pow2(0, 4), Axis::token_axis()])])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    /// Branch, shared branch and residual in; the new residual and its norm out.
    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        grid.too_large_to_profile(|cell| {
            cell[0] * f64::from(config.hidden.get()
                    * ((2 + u32::from(config.has_shared)) * config.dtype.size_bytes() + 2 * config.residual_dtype.size_bytes()))
        })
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
                .with("residual_dtype", config.residual_dtype.as_str())
                .with("has_shared", config.has_shared)
        })
    }
}

register_kernel!(
    SandwichGatedResidualRmsNormKernel,
    SandwichGatedResidualRmsNormSpec
);

#[cfg(test)]
mod tests {
    use super::{
        SandwichGatedResidualRmsNormKernelConfig, SandwichGatedResidualRmsNormKernelInput,
        SandwichGatedResidualRmsNormSpec,
    };
    use crate::bridge::DType;
    use crate::cache::CacheKind;
    use crate::kernels::engine::{KernelConfig, KernelSpec};
    use crate::SweepCoords;
    use serde_json::Value;

    fn config(has_shared: bool) -> SandwichGatedResidualRmsNormKernelConfig {
        SandwichGatedResidualRmsNormKernelConfig {
            backends: vec!["vllm_triton"],
            gpu_name: "NVIDIA B200".to_string(),
            hidden: 8192.into(),
            dtype: DType::Bf16,
            residual_dtype: DType::Fp32,
            has_shared,
        }
    }

    /// Catches drift between the Rust KIND / Input projection and the Python
    /// schema (`m` as the sole 1D runtime sweep axis).
    #[test]
    fn identity_and_input_coords_match_python_contract() {
        let cfg = config(false);
        assert_eq!(
            SandwichGatedResidualRmsNormSpec::KIND,
            "sandwich_gated_residual_rms_norm"
        );
        assert_eq!(
            SandwichGatedResidualRmsNormSpec::profile_kind(),
            "sandwich_gated_residual_rms_norm"
        );
        assert_eq!(cfg.compute_dtype(), Some(DType::Bf16));
        assert_eq!(cfg.kv_dtype(), None);

        let input = SandwichGatedResidualRmsNormKernelInput { m: 128 };
        assert_eq!(&*input.coords(), &[128.0]);
        assert_eq!(
            SandwichGatedResidualRmsNormKernelInput::coord_field_names(),
            &["m"]
        );
    }

    /// Catches a sweep grid that drops small sequence-parallel shards (`m=1..1024`)
    /// or exceeds the 500-coordinate profiling ceiling.
    #[test]
    fn sweep_grid_covers_decode_and_prefill_under_ceiling() {
        let cfg = config(false);
        let grid = SandwichGatedResidualRmsNormSpec::sweep_grid(&cfg);
        assert_eq!(grid.axes().len(), 1);
        let axis = &grid.axes()[0];
        assert!(axis.windows(2).all(|w| w[0] < w[1]));
        for m in [
            1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 65536.0,
        ] {
            assert!(axis.contains(&m), "missing m={m}");
        }
        assert!(axis.len() <= 500);
        assert_eq!(
            SandwichGatedResidualRmsNormSpec::cache_kind("vllm_triton"),
            CacheKind::Cache1DLinear
        );
    }

    /// Catches a missing, misspelled, or mistyped Python KernelArgs field in
    /// the enumerated bridge payload (especially `residual_dtype` and `has_shared`).
    #[test]
    fn enumerate_emits_exact_python_args_for_both_shared_modes() {
        for has_shared in [false, true] {
            let cfg = config(has_shared);
            let grid = SandwichGatedResidualRmsNormSpec::sweep_grid(&cfg);
            let payloads = SandwichGatedResidualRmsNormSpec::enumerate(&cfg, &grid, "vllm_triton");
            assert_eq!(payloads.len(), grid.axes()[0].len());
            let first = &payloads[0];
            let fields = first.fields();
            let field_names: Vec<&str> = fields.keys().map(String::as_str).collect();
            assert_eq!(
                field_names,
                [
                    "backend",
                    "dtype",
                    "has_shared",
                    "hidden",
                    "m",
                    "residual_dtype"
                ]
            );
            assert_eq!(fields.get("backend"), Some(&Value::from("vllm_triton")));
            assert_eq!(fields.get("m"), Some(&Value::from(1_u32)));
            assert_eq!(fields.get("hidden"), Some(&Value::from(8192_u32)));
            assert_eq!(fields.get("dtype"), Some(&Value::from("bf16")));
            assert_eq!(fields.get("residual_dtype"), Some(&Value::from("fp32")));
            assert_eq!(fields.get("has_shared"), Some(&Value::from(has_shared)));
            assert_eq!(first.backend(), Some("vllm_triton"));
        }
    }
}
