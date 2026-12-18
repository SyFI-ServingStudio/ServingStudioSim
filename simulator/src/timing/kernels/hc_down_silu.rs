//! A gated hyper-connection module's down projection fused with its SiLU
//! epilogue: vLLM's CuTe-DSL `hc_down_silu` (`models/qwen4_exp/nvidia/ops/
//! cute_dsl/hc_down_silu.py`), one launch for the merged low-rank down and
//! injection GEMM plus `silu(acc / hc_mult)`.
//!
//! The Config, Input and payload are shared with `hc_up_gate_mix`: both kinds are
//! keyed by the stream geometry and the low-rank width, swept over `num_tokens`.
//! The CuTe-DSL launch serves `M <= HC_DOWN_SILU_MAX_M`; the model's larger-M
//! paths are other launches that this kind does not price.

use crate::timing::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::timing::cache::CacheKind;
use crate::timing::kernels::engine::{register_kernel, KernelSpec};
use crate::timing::kernels::mhc_pre_rms_norm::MhcRmsNormKernelInput;
use crate::timing::sweep::{Axis, SweepGrid};
use crate::timing::{Dim, KernelConfig};

/// Largest `M` the CuTe-DSL `hc_down_silu` serves (vLLM `MAX_FUSED_M`).
pub const HC_DOWN_SILU_MAX_M: u32 = 48;

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct HcFusedKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub hidden_size: Dim,
    pub hc_mult: u32,
    pub hc_lowrank: u32,
    #[compute_dtype]
    pub hidden_dtype: DType,
}

/// Rows of the launch: the multi-stream residual kinds' shared Input, so the
/// per-slot log records them as one variant.
pub type HcFusedKernelInput = MhcRmsNormKernelInput;

/// Every row count 1..=4 (the FMA backend compiles per `M`) and 5..=`max_m` in
/// steps that follow the split-K plan boundaries (5, 17 and 33).
pub(crate) fn small_m_grid(max_m: u32) -> SweepGrid {
    let m = [1, 2, 3, 4, 5, 6, 8, 12, 16, 17, 20, 24, 32, 33, 40, 48]
        .into_iter()
        .filter(|&m| m <= max_m);
    SweepGrid::new(vec![Axis::values(m)])
}

pub(crate) fn enumerate(
    config: &HcFusedKernelConfig,
    grid: &SweepGrid,
    backend: &'static str,
) -> Vec<ArgsPayload> {
    grid.expand_1d(|num_tokens| {
        ArgsPayload::new()
            .with("backend", backend)
            .with("num_tokens", num_tokens as u32)
            .with("hidden_size", config.hidden_size.get())
            .with("hc_mult", config.hc_mult)
            .with("hc_lowrank", config.hc_lowrank)
            .with("hidden_dtype", config.hidden_dtype.as_str())
    })
}

pub struct HcDownSiluSpec;

impl KernelSpec for HcDownSiluSpec {
    type Config = HcFusedKernelConfig;
    type Input = HcFusedKernelInput;

    const KIND: KernelKind = "hc_down_silu";

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        small_m_grid(HC_DOWN_SILU_MAX_M)
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        enumerate(config, grid, backend)
    }
}

register_kernel!(HcDownSiluKernel, HcDownSiluSpec);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enumerate_emits_the_python_args_up_to_the_cute_dsl_limit() {
        let cfg = HcFusedKernelConfig {
            backends: vec!["vllm_cute_dsl"],
            gpu_name: "NVIDIA B200".into(),
            hidden_size: 2048.into(),
            hc_mult: 4,
            hc_lowrank: 256,
            hidden_dtype: DType::Bf16,
        };
        let grid = HcDownSiluSpec::sweep_grid(&cfg);
        let specs = HcDownSiluSpec::enumerate(&cfg, &grid, "vllm_cute_dsl");
        let names: Vec<&str> = specs[0].fields().keys().map(String::as_str).collect();
        assert_eq!(
            names,
            [
                "backend",
                "hc_lowrank",
                "hc_mult",
                "hidden_dtype",
                "hidden_size",
                "num_tokens"
            ]
        );
        let ms: Vec<u64> = specs
            .iter()
            .map(|s| s.fields()["num_tokens"].as_u64().unwrap())
            .collect();
        assert_eq!(ms.first(), Some(&1));
        assert_eq!(ms.last(), Some(&u64::from(HC_DOWN_SILU_MAX_M)));
    }
}
