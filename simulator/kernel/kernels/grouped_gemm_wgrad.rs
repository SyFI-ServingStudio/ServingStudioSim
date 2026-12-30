//! `grouped_gemm_wgrad`: gradients of the MoE expert weights, one weight_grad[n, k] (fp32) = output_gradᵀ · input per local
//! expert. The reduction dimension is the number of rows routed to that expert (its token-expert assignments).
//!
//! A training kernel (the grouped GEMM backward of TorchTitan / Megatron). The payload fields (backend, n, k, dtype,
//! num_local_experts, per_group_batches) match the Python `GroupedGemmWgradArgs`.
//!
//! Load is modeled as in the forward's `grouped_gemm`: this rank's distribution `local_ppm` is part of the Config identity, the
//! only swept input is `global_expert_selections` (all tokens in the EP group × top_k), and enumerate splits it into rows per
//! expert by `local_ppm`. Here the rows are the inner dimension, so the output stays num_local_experts × n × k.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::routing::RoutingDistribution;
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct GroupedGemmWgradKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    /// Output width of the forward expert gemm (rows of an expert's weight).
    pub n: Dim,
    /// Input width of the forward expert gemm (columns of an expert's weight).
    pub k: Dim,
    #[compute_dtype]
    pub dtype: DType,
    /// Load distribution over this rank's experts: a slice of the global one, `len` = local experts. As in `grouped_gemm`.
    pub local_ppm: Vec<u32>,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct GroupedGemmWgradKernelInput {
    /// Token-expert assignments in the whole EP group (all tokens × top_k).
    pub global_expert_selections: u32,
}

pub struct GroupedGemmWgradSpec;

impl KernelSpec for GroupedGemmWgradSpec {
    type Config = GroupedGemmWgradKernelConfig;
    type Input = GroupedGemmWgradKernelInput;

    const KIND: KernelKind = "grouped_gemm_wgrad";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        // A training micro-batch has hundreds of thousands to millions of assignments per EP group: 2^13 .. 2^23 above the token axis.
        SweepGrid::new(vec![Axis::chain([Axis::token_axis(), Axis::pow2(13, 23)])])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn enumerate(config: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        let num_local_experts = config.local_ppm.len() as u32;
        grid.expand_1d(|global_expert_selections| {
            let per_group_batches = RoutingDistribution::to_per_expert_counts(global_expert_selections as u32, &config.local_ppm);
            ArgsPayload::new()
                .with("backend", backend)
                .with("n", config.n.get())
                .with("k", config.k.get())
                .with("dtype", config.dtype.as_str())
                .with("num_local_experts", num_local_experts)
                .with("per_group_batches", per_group_batches)
        })
    }
}

register_kernel!(GroupedGemmWgradKernel, GroupedGemmWgradSpec);

#[cfg(test)]
mod tests {
    use super::{GroupedGemmWgradKernelConfig, GroupedGemmWgradKernelInput, GroupedGemmWgradSpec};
    use crate::bridge::DType;
    use crate::kernels::engine::KernelSpec;
    use crate::{Dim, SlotInput, SweepCoords};
    use serde_json::Value;

    fn config() -> GroupedGemmWgradKernelConfig {
        GroupedGemmWgradKernelConfig {
            backends: vec!["placeholder"],
            gpu_name: "B200".to_string(),
            n: Dim::lit(4096),
            k: Dim::lit(4096),
            dtype: DType::Bf16,
            local_ppm: vec![300_000, 200_000],
        }
    }

    #[test]
    fn sweep_axis_is_strictly_increasing_and_reaches_millions() {
        let grid = GroupedGemmWgradSpec::sweep_grid(&config());
        assert_eq!(grid.axes().len(), 1);
        let axis = &grid.axes()[0];
        assert!(axis.windows(2).all(|window| window[0] < window[1]));
        assert_eq!(axis.last().copied(), Some(f64::from(1u32 << 23)));
    }

    #[test]
    fn input_converts_to_slot_input() {
        let input = GroupedGemmWgradKernelInput { global_expert_selections: 2048 };
        assert_eq!(&*input.coords(), &[2048.0]);
        assert!(matches!(SlotInput::from(input), SlotInput::GroupedGemmWgrad(_)));
    }

    /// These payload fields are the contract with the Python `GroupedGemmWgradArgs`.
    #[test]
    fn enumerate_emits_contract_fields_and_per_expert_rows() {
        let config = config();
        let payloads = GroupedGemmWgradSpec::enumerate(&config, &GroupedGemmWgradSpec::sweep_grid(&config), "placeholder");
        let fields = payloads[0].fields();
        let mut names: Vec<&str> = fields.keys().map(String::as_str).collect();
        names.sort_unstable();
        let mut expected = vec!["backend", "n", "k", "dtype", "num_local_experts", "per_group_batches"];
        expected.sort_unstable();
        assert_eq!(names, expected);
        assert_eq!(fields.get("num_local_experts"), Some(&Value::from(2_u32)));
        let batches = fields.get("per_group_batches").and_then(Value::as_array).expect("per_group_batches is an array");
        assert_eq!(batches.len(), 2);
        assert_eq!(payloads[0].backend(), Some("placeholder"));
    }
}
