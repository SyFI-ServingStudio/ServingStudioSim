//! `multi_tensor_l2norm`: L2 norm of the gradients, for gradient clipping. Reads each fp32 main_grad element once and outputs one scalar.
//!
//! The multi-tensor kernel of Apex / Transformer Engine: one launch covers a list of tensors, and its cost depends on the total
//! element count, not on how the tensors split it. The payload fields (backend, num_elements) match the Python `MultiTensorL2normArgs`.

use crate::bridge::{de_backends, ArgsPayload, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MultiTensorL2normKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct MultiTensorL2normKernelInput {
    /// Elements this launch covers (the rank's own share).
    pub num_elements: u64,
}

pub struct MultiTensorL2normSpec;

impl KernelSpec for MultiTensorL2normSpec {
    type Config = MultiTensorL2normKernelConfig;
    type Input = MultiTensorL2normKernelInput;

    const KIND: KernelKind = "multi_tensor_l2norm";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        // 2^16 .. 2^34 elements (from a few hundred thousand in one layer to over ten billion in a whole model, per rank).
        SweepGrid::new(vec![Axis::pow2(16, 34)])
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

register_kernel!(MultiTensorL2normKernel, MultiTensorL2normSpec);


#[cfg(test)]
mod tests {
    use super::{MultiTensorL2normKernelConfig, MultiTensorL2normSpec};
    use crate::kernels::engine::KernelSpec;

    fn config() -> MultiTensorL2normKernelConfig {
        MultiTensorL2normKernelConfig { backends: vec!["placeholder"], gpu_name: "B200".to_string() }
    }

    #[test]
    fn sweep_grid_has_expected_points() {
        let grid = MultiTensorL2normSpec::sweep_grid(&config());
        assert_eq!(grid.axes().len(), 1);
        assert_eq!(grid.axes()[0].len(), 19);
    }

    /// These payload fields are the contract with the Python `MultiTensorL2normArgs`.
    #[test]
    fn enumerate_emits_contract_fields() {
        let config = config();
        let payloads = MultiTensorL2normSpec::enumerate(&config, &MultiTensorL2normSpec::sweep_grid(&config), "placeholder");
        let mut fields: Vec<&str> = payloads[0].fields().keys().map(String::as_str).collect();
        fields.sort_unstable();
        let mut expected = vec!["backend", "num_elements"];
        expected.sort_unstable();
        assert_eq!(fields, expected);
        assert_eq!(payloads[0].backend(), Some("placeholder"));
    }
}
