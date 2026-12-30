//! Fused QR/KV RMSNorm launch.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct QKvRmsNormKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub q_dim: Dim,
    pub kv_dim: Dim,
    pub rms_eps_bits: u64,
    #[compute_dtype]
    pub dtype: DType,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct QKvRmsNormKernelInput {
    pub num_tokens: u32,
}

pub struct QKvRmsNormSpec;

impl KernelSpec for QKvRmsNormSpec {
    type Config = QKvRmsNormKernelConfig;
    type Input = QKvRmsNormKernelInput;
    const KIND: KernelKind = "q_kv_rms_norm";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::HeldOut);

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        // vLLM's fused_q_kv_rmsnorm turns the row widths into constexpr block
        // sizes, so any widths launch; eps is a runtime scalar.
        anyhow::ensure!(config.q_dim.get() > 0 && config.kv_dim.get() > 0, "q_dim and kv_dim must be positive");
        let eps = f64::from_bits(config.rms_eps_bits);
        anyhow::ensure!(eps.is_finite() && eps > 0.0, "rms_eps must be positive and finite, got {eps}");
        Ok(())
    }

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        let mut tokens = Axis::chain([Axis::pow2(0, 4), Axis::token_axis()]);
        tokens.sort_by(f64::total_cmp);
        tokens.dedup();
        SweepGrid::new(vec![tokens])
    }

    fn cache_kind(_: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_1d(|tokens| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_tokens", tokens as u32)
                .with("q_dim", config.q_dim.get())
                .with("kv_dim", config.kv_dim.get())
                .with("rms_eps", f64::from_bits(config.rms_eps_bits))
                .with("dtype", config.dtype.as_str())
        })
    }
}

register_kernel!(QKvRmsNormKernel, QKvRmsNormSpec);
