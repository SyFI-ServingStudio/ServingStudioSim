//! The mHC mixes of one sub-layer on their own: statistics of the residual streams, the projection to the pre, post and comb coefficients,
//! and the Sinkhorn rounds on comb. An engine that launches them apart from the combine can run them beside the sub-layer before.
//!
//! The query is the call's token count. `max_tokens_per_rank` only bounds the token axis.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{register_kernel, Basis, KernelSpec, PastGrid};
use crate::kernels::mega_moe::token_points;
use crate::kernels::mhc_pre_rms_norm::MhcRmsNormKernelInput;
use crate::sweep::SweepGrid;
use crate::{Dim, KernelConfig};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MhcMixStatsSinkhornKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub hidden_size: Dim,
    pub hc_mult: u32,
    pub sinkhorn_iters: u32,
    #[compute_dtype]
    pub hidden_dtype: DType,
    /// Largest token count of one call. Bounds the token axis only.
    pub max_tokens_per_rank: u32,
}

pub struct MhcMixStatsSinkhornSpec;

impl KernelSpec for MhcMixStatsSinkhornSpec {
    type Config = MhcMixStatsSinkhornKernelConfig;
    type Input = MhcRmsNormKernelInput;

    const KIND: KernelKind = "mhc_mix_stats_sinkhorn";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![token_points(config.max_tokens_per_rank)])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn enumerate(config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_1d(|num_tokens| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_tokens", num_tokens as u32)
                .with("hidden_size", config.hidden_size.get())
                .with("hc_mult", config.hc_mult)
                .with("sinkhorn_iters", config.sinkhorn_iters)
                .with("hidden_dtype", config.hidden_dtype.as_str())
        })
    }
}

register_kernel!(MhcMixStatsSinkhornKernel, MhcMixStatsSinkhornSpec);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::mhc_combine_rms_norm::{MhcCombineRmsNormKernelConfig, MhcCombineRmsNormSpec};

    /// Catches an argument the Python schemas do not have, and a grid that runs past the deployment's largest call.
    #[test]
    fn rows_carry_the_python_args_up_to_the_largest_call() {
        let mix = MhcMixStatsSinkhornKernelConfig {
            backends: vec!["sglang_triton"], gpu_name: "NVIDIA RTX PRO 6000 Blackwell Server Edition".into(), hidden_size: 5120.into(), hc_mult: 4,
            sinkhorn_iters: 20, hidden_dtype: DType::Bf16, max_tokens_per_rank: 96,
        };
        let rows = MhcMixStatsSinkhornSpec::enumerate(&mix, &MhcMixStatsSinkhornSpec::sweep_grid(&mix), "sglang_triton");
        let tokens: Vec<u64> = rows.iter().map(|row| row.uint("num_tokens")).collect();
        assert_eq!(tokens, [1, 2, 4, 8, 16, 32, 64, 128]);
        assert_eq!(
            serde_json::to_value(rows[0].fields()).unwrap(),
            serde_json::json!({"backend": "sglang_triton", "num_tokens": 1, "hidden_size": 5120, "hc_mult": 4, "sinkhorn_iters": 20, "hidden_dtype": "bf16"})
        );
        let combine = MhcCombineRmsNormKernelConfig {
            backends: mix.backends, gpu_name: mix.gpu_name, hidden_size: mix.hidden_size, hc_mult: 4, hidden_dtype: DType::Bf16, max_tokens_per_rank: 1,
        };
        let rows = MhcCombineRmsNormSpec::enumerate(&combine, &MhcCombineRmsNormSpec::sweep_grid(&combine), "sglang_triton");
        assert_eq!(rows.len(), 1);
        assert_eq!(
            serde_json::to_value(rows[0].fields()).unwrap(),
            serde_json::json!({"backend": "sglang_triton", "num_tokens": 1, "hidden_size": 5120, "hc_mult": 4, "hidden_dtype": "bf16"})
        );
    }
}
