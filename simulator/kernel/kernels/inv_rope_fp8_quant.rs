//! Fused inverse-RoPE and grouped FP8 quantization.

use crate::bridge::{de_backends, ArgsPayload, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

/// The one output shape the runner builds; the rows carry no shape of their own.
const PROFILED_HEADS: u32 = 64;
const PROFILED_HEAD_DIM: u32 = 512;

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct InvRopeFp8QuantKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub num_heads: Dim,
    pub head_dim: Dim,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct InvRopeFp8QuantKernelInput {
    pub num_tokens: u32,
}

pub struct InvRopeFp8QuantSpec;

impl KernelSpec for InvRopeFp8QuantSpec {
    type Config = InvRopeFp8QuantKernelConfig;
    type Input = InvRopeFp8QuantKernelInput;

    const KIND: KernelKind = "inv_rope_fp8_quant";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::HeldOut);

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        let (heads, head_dim) = (config.num_heads.get(), config.head_dim.get());
        anyhow::ensure!(
            (heads, head_dim) == (PROFILED_HEADS, PROFILED_HEAD_DIM),
            "inv_rope_fp8_quant is profiled at {PROFILED_HEADS} heads of {PROFILED_HEAD_DIM}, not {heads} of {head_dim}"
        );
        Ok(())
    }

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        // The production Triton kernel switches from one to four tokens per
        // program at 512, so retain both adjacent sides of that boundary.
        // 8192 is where the measurements stop, not a kernel limit: tokens ride
        // on grid.x, so the kernel and the runner take any positive count.
        let mut tokens = Axis::chain([
            Axis::pow2(0, 8),
            Axis::values([511, 512, 513]),
            Axis::token_axis()
                .into_iter()
                .filter(|&num_tokens| num_tokens <= 8192.0)
                .collect(),
        ]);
        tokens.sort_by(f64::total_cmp);
        tokens.dedup();
        SweepGrid::new(vec![tokens])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn enumerate(
        _config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_1d(|num_tokens| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_tokens", num_tokens as u32)
        })
    }
}

register_kernel!(InvRopeFp8QuantKernel, InvRopeFp8QuantSpec);

#[cfg(test)]
mod tests {
    use super::{InvRopeFp8QuantKernelConfig, InvRopeFp8QuantSpec};
    use crate::kernels::engine::KernelSpec;

    #[test]
    fn sweep_preserves_the_production_coarsening_boundary() {
        let config = InvRopeFp8QuantKernelConfig {
            backends: vec!["vllm_triton"],
            gpu_name: "NVIDIA H200".to_string(),
            num_heads: 64.into(),
            head_dim: 512.into(),
        };
        let grid = InvRopeFp8QuantSpec::sweep_grid(&config);
        let axis = &grid.axes()[0];
        for num_tokens in [1.0, 511.0, 512.0, 513.0, 8192.0] {
            assert!(axis.contains(&num_tokens));
        }
        assert!(axis.iter().all(|&num_tokens| num_tokens <= 8192.0));
    }

    /// A model of another shape must not be given this shape's price.
    #[test]
    fn another_output_shape_is_an_error() {
        let config = |head_dim: u32| InvRopeFp8QuantKernelConfig {
            backends: vec!["vllm_triton"],
            gpu_name: "NVIDIA H200".to_string(),
            num_heads: 64.into(),
            head_dim: head_dim.into(),
        };
        assert!(InvRopeFp8QuantSpec::validate_config(&config(512)).is_ok());
        assert!(InvRopeFp8QuantSpec::validate_config(&config(256)).is_err());
    }
}
