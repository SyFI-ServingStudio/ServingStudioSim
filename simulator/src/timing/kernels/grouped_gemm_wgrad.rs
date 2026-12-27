//! `grouped_gemm_wgrad`：MoE 专家权重的梯度，每个本地专家一个 weight_grad[n, k] (fp32) = output_gradᵀ · input，
//! 归约维是这个专家分到的行数（token-expert 分配数）。
//!
//! 训练 kernel（TorchTitan / Megatron 的 grouped GEMM backward）。Rust 侧先定契约：Python 的 `GroupedGemmWgradArgs`
//! 以后照这里的 payload 字段（backend, n, k, dtype, num_local_experts, per_group_batches）实现 runner。
//!
//! 与 forward 的 `grouped_gemm` 同一套分布敏感的写法：本 rank 专家的负载分布 `local_ppm` 是 Config 的身份，
//! 运行时只扫一个标量 `global_expert_selections`（EP 组里全部 token × top_k），enumerate 时按 `local_ppm`
//! 切成每个专家的行数。不同在于每个专家的行数是内维（输出大小固定为 num_local_experts × n × k）。

use crate::timing::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::timing::cache::CacheKind;
use crate::timing::kernels::engine::{register_kernel, KernelSpec};
use crate::timing::routing::RoutingDistribution;
use crate::timing::sweep::{Axis, SweepGrid};
use crate::timing::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct GroupedGemmWgradKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    /// forward 专家 gemm 的输出宽度（专家 weight 的行数）。
    pub n: Dim,
    /// forward 专家 gemm 的输入宽度（专家 weight 的列数）。
    pub k: Dim,
    #[compute_dtype]
    pub dtype: DType,
    /// 本 rank 本地专家的负载分布（全局分布的一段，`len` = 本地专家数）。同 `grouped_gemm`。
    pub local_ppm: Vec<u32>,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct GroupedGemmWgradKernelInput {
    /// EP 组里全部 token-expert 分配数（全部 token × top_k）。
    pub global_expert_selections: u32,
}

pub struct GroupedGemmWgradSpec;

impl KernelSpec for GroupedGemmWgradSpec {
    type Config = GroupedGemmWgradKernelConfig;
    type Input = GroupedGemmWgradKernelInput;

    const KIND: KernelKind = "grouped_gemm_wgrad";

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        // 训练的一个 micro-batch 在 EP 组里有几十万到几百万次分配：token 轴之上再接 2^13 .. 2^23。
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
    use crate::timing::bridge::DType;
    use crate::timing::kernels::engine::KernelSpec;
    use crate::timing::{Dim, SlotInput, SweepCoords};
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

    /// 线上字段是给 Python `GroupedGemmWgradArgs` 的契约。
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
        let batches = fields.get("per_group_batches").and_then(Value::as_array).expect("per_group_batches 是数组");
        assert_eq!(batches.len(), 2);
        assert_eq!(payloads[0].backend(), Some("placeholder"));
    }
}
