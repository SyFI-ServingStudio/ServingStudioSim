//! SGLang deferred-MoE finalize with an optional fused shared-expert add.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind, INDEX_32BIT_ELEMENTS};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MoeFinalizeFuseSharedKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub top_k: u32,
    pub hidden_dim: Dim,
    #[compute_dtype]
    pub dtype: DType,
    pub fuse_shared_output: bool,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct MoeFinalizeFuseSharedKernelInput {
    pub num_tokens: u32,
}

pub struct MoeFinalizeFuseSharedSpec;

impl KernelSpec for MoeFinalizeFuseSharedSpec {
    type Config = MoeFinalizeFuseSharedKernelConfig;
    type Input = MoeFinalizeFuseSharedKernelInput;

    const KIND: KernelKind = "moe_finalize_fuse_shared";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::HeldOut);

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![Axis::chain([
            Axis::values([1, 4, 8, 16, 32, 48]),
            Axis::token_axis(),
        ])])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    /// Input plus output of a launch.
    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        grid.too_large_to_profile(|cell| {
            cell[0] * f64::from((config.top_k + 1 + u32::from(config.fuse_shared_output)) * config.hidden_dim.get() * config.dtype.size_bytes())
        })
    }

    /// The kernel refuses selected rows past 32-bit offsets
    /// (`moe_finalize_fuse_shared.cuh`: "gemm2_out too large"): 87,381 tokens of
    /// 8 x 6144 run, 87,382 do not.
    fn backend_runs(_config: &Self::Config, _backend: &'static str, spec: &ArgsPayload) -> bool {
        spec.uint("num_tokens") * spec.uint("top_k") * spec.uint("hidden_dim") < INDEX_32BIT_ELEMENTS
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_1d(|num_tokens| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_tokens", num_tokens as u32)
                .with("top_k", config.top_k)
                .with("hidden_dim", config.hidden_dim.get())
                .with("dtype", config.dtype.as_str())
                .with("fuse_shared_output", config.fuse_shared_output)
        })
    }
}

register_kernel!(MoeFinalizeFuseSharedKernel, MoeFinalizeFuseSharedSpec);

#[cfg(test)]
mod tests {
    use super::{
        MoeFinalizeFuseSharedKernelConfig, MoeFinalizeFuseSharedKernelInput,
        MoeFinalizeFuseSharedSpec,
    };
    use crate::bridge::DType;
    use crate::cache::CacheKind;
    use crate::kernels::engine::{KernelConfig, KernelSpec};
    use crate::{SlotInput, SweepCoords};
    use serde_json::Value;

    fn config(fuse_shared_output: bool) -> MoeFinalizeFuseSharedKernelConfig {
        MoeFinalizeFuseSharedKernelConfig {
            backends: vec!["sglang_cuda"],
            gpu_name: "NVIDIA B200".to_string(),
            top_k: 8,
            hidden_dim: 6144.into(),
            dtype: DType::Bf16,
            fuse_shared_output,
        }
    }

    #[test]
    fn payload_matches_python_schema_and_token_coordinates() {
        let config = config(true);
        let grid = MoeFinalizeFuseSharedSpec::sweep_grid(&config);
        let axis = &grid.axes()[0];
        assert_eq!(axis.len(), 72);
        assert_eq!(axis.first(), Some(&1.0));
        assert_eq!(axis.last(), Some(&1_048_576.0));
        for anchor in [32.0, 48.0, 2_048.0, 8_192.0] {
            assert!(axis.contains(&anchor), "token grid is missing {anchor}");
        }
        assert!(matches!(
            MoeFinalizeFuseSharedSpec::cache_kind("sglang_cuda"),
            CacheKind::Cache1DLinear
        ));

        let payloads = MoeFinalizeFuseSharedSpec::enumerate(&config, &grid, "sglang_cuda");
        assert_eq!(payloads.last().unwrap().fields()["num_tokens"], 1_048_576);
        let payload = &payloads[0];
        let fields = payload.fields();
        assert_eq!(fields.len(), 6);
        assert_eq!(fields["backend"], Value::from("sglang_cuda"));
        assert_eq!(fields["num_tokens"], Value::from(1_u32));
        assert_eq!(fields["top_k"], Value::from(8_u32));
        assert_eq!(fields["hidden_dim"], Value::from(6144_u32));
        assert_eq!(fields["dtype"], Value::from("bf16"));
        assert_eq!(fields["fuse_shared_output"], Value::from(true));
        assert_eq!(config.compute_dtype(), Some(DType::Bf16));
        assert_eq!(config.kv_dtype(), None);

        let input = MoeFinalizeFuseSharedKernelInput { num_tokens: 32 };
        assert_eq!(&*input.coords(), &[32.0]);
        assert_eq!(
            MoeFinalizeFuseSharedKernelInput::coord_field_names(),
            &["num_tokens"]
        );
        let slot: SlotInput = input.into();
        assert!(matches!(&slot, SlotInput::MoeFinalizeFuseShared(_)));
        assert_eq!(
            serde_json::to_value(slot).unwrap(),
            serde_json::json!({"num_tokens": 32})
        );
    }

    #[test]
    fn shared_output_fusion_is_config_identity() {
        assert_ne!(config(true), config(false));
    }
}
