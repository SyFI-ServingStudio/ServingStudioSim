//! `multi_tensor_adam`: one AdamW step. Updates the fp32 master param, exp_avg and exp_avg_sq from main_grad and writes a bf16 model param.
//!
//! The multi-tensor kernel of Apex / Transformer Engine: one launch covers a list of tensors, and its cost depends on the total
//! element count, not on how the tensors split it. The payload fields (backend, num_elements) match the Python `MultiTensorAdamArgs`.

use crate::bridge::{de_backends, ArgsPayload, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MultiTensorAdamKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct MultiTensorAdamKernelInput {
    /// Elements this launch covers (the rank's own share).
    pub num_elements: u64,
}

pub struct MultiTensorAdamSpec;

impl KernelSpec for MultiTensorAdamSpec {
    type Config = MultiTensorAdamKernelConfig;
    type Input = MultiTensorAdamKernelInput;

    const KIND: KernelKind = "multi_tensor_adam";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        // 2^16 .. 2^33 elements (from a few hundred thousand in one layer to billions in a whole model, per rank).
        // Why 2^33: a launch needs the fp32 parameters, gradients and two moments (the runner allocates only these four). At 2^34
        // they take 4 × 64 GiB = 256 GiB, more than a B200's 180 GB; at 2^33 they take 128 GiB. No training rank reaches 2^34: the
        // fp32 master parameters and two moments alone would be 192 GiB. GLM-5.3-Flash steps layer by layer (one layer's shard per
        // call), and at EP16 × eFSDP4 a rank's whole optimizer state is 65 GiB (about 5.9e9 elements < 2^33).
        // Beyond the grid, extrapolate linearly from the last segment, which is already a bandwidth-limited line.
        SweepGrid::new(vec![Axis::pow2(16, 33)])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn enumerate(_config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand_1d(|num_elements| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_elements", num_elements as u64)
        })
    }
}

register_kernel!(MultiTensorAdamKernel, MultiTensorAdamSpec);


#[cfg(test)]
mod tests {
    use super::{MultiTensorAdamKernelConfig, MultiTensorAdamSpec};
    use crate::kernels::engine::KernelSpec;

    fn config() -> MultiTensorAdamKernelConfig {
        MultiTensorAdamKernelConfig { backends: vec!["placeholder"], gpu_name: "B200".to_string() }
    }

    #[test]
    fn sweep_grid_has_expected_points() {
        let grid = MultiTensorAdamSpec::sweep_grid(&config());
        assert_eq!(grid.axes().len(), 1);
        assert_eq!(grid.axes()[0].len(), 18);
    }

    /// These payload fields are the contract with the Python `MultiTensorAdamArgs`.
    #[test]
    fn enumerate_emits_contract_fields() {
        let config = config();
        let payloads = MultiTensorAdamSpec::enumerate(&config, &MultiTensorAdamSpec::sweep_grid(&config), "placeholder");
        let mut fields: Vec<&str> = payloads[0].fields().keys().map(String::as_str).collect();
        fields.sort_unstable();
        let mut expected = vec!["backend", "num_elements"];
        expected.sort_unstable();
        assert_eq!(fields, expected);
        assert_eq!(payloads[0].backend(), Some("placeholder"));
    }
}
