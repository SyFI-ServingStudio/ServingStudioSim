//! Sink-renormalized MoE gate select: one gate-select call (vLLM's `inkling_gate_select`) per MoE layer.
//!
//! On the router GEMM's fp32 logits (`num_routed_experts` routed columns, then
//! `num_shared_experts` sink columns, then GEMM padding up to
//! `logits_row_stride`) each token scores the routed experts as
//! `sigmoid(l) + bias`, keeps the `top_k` best, and renormalizes the selected
//! raw logits jointly with the sink logits (`sigmoid(l) / Σ sigmoid(l)`, times
//! `route_scale` and the global scale). Output: ids and weights
//! `[T, top_k + num_shared_experts]`, sinks last. The sinks are the model's
//! shared experts (`num_shared_experts`): every token activates them, weighted
//! by the same renormalization. One Triton program per token, one launch, so
//! `num_tokens` is the only input.
//!
//! The grid holds every CUDA-graph capture size vLLM pads a batch to up to the
//! 2048-token `max_num_batched_tokens` (1, 2, 4, then steps of 8 to 256 and 16
//! to 2048), so graph-padded calls read a profiled row, plus a few sizes past
//! it for extrapolation.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MoeSinkGateSelectKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    /// Experts top-k selects from.
    pub num_routed_experts: u32,
    /// Shared experts, which act as sinks: every token activates them and
    /// their logits follow the routed ones.
    pub num_shared_experts: u32,
    /// Routed experts selected per token.
    pub top_k: u32,
    /// Row stride of the logits: routed + sink columns plus the router GEMM's
    /// padding (e.g. 258 padded to 264).
    pub logits_row_stride: u32,
    /// Per-expert selection bias added to the sigmoid scores.
    pub has_bias: bool,
    /// Checkpoint global scale multiplied into the weights.
    pub has_global_scale: bool,
    #[compute_dtype]
    pub logits_dtype: DType,
}

#[derive(SweepCoords, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MoeSinkGateSelectKernelInput {
    pub num_tokens: u32,
}

pub struct MoeSinkGateSelectSpec;

impl KernelSpec for MoeSinkGateSelectSpec {
    type Config = MoeSinkGateSelectKernelConfig;
    type Input = MoeSinkGateSelectKernelInput;
    const KIND: KernelKind = "moe_sink_gate_select";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::HeldOut);

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        anyhow::ensure!(
            config.top_k >= 1 && config.top_k <= config.num_routed_experts,
            "top_k must be in [1, num_routed_experts], got {}/{}",
            config.top_k,
            config.num_routed_experts
        );
        // The kernel spans the selected set with tl.arange(0, K + S).
        let selected = u64::from(config.top_k) + u64::from(config.num_shared_experts);
        anyhow::ensure!(selected.is_power_of_two(), "top_k + num_shared_experts must be a power of two, got {selected}");
        anyhow::ensure!(
            u64::from(config.logits_row_stride) >= u64::from(config.num_routed_experts) + u64::from(config.num_shared_experts),
            "logits_row_stride {} does not cover the routed and sink columns",
            config.logits_row_stride
        );
        // inkling_gate_select asserts fp32 logits.
        anyhow::ensure!(config.logits_dtype == DType::Fp32, "gate select needs fp32 logits, not {}", config.logits_dtype.as_str());
        Ok(())
    }

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![Axis::chain([
            Axis::values([1, 2, 4]),
            Axis::arithmetic(8, 256, 8),
            Axis::arithmetic(272, 2048, 16),
            Axis::values([3072, 4096, 6144, 8192, 16384]),
        ])])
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
                .with("num_routed_experts", config.num_routed_experts)
                .with("num_shared_experts", config.num_shared_experts)
                .with("top_k", config.top_k)
                .with("logits_row_stride", config.logits_row_stride)
                .with("has_bias", config.has_bias)
                .with("has_global_scale", config.has_global_scale)
                .with("logits_dtype", config.logits_dtype.as_str())
        })
    }
}

register_kernel!(MoeSinkGateSelectKernel, MoeSinkGateSelectSpec);

#[cfg(test)]
mod tests {
    use super::*;

    fn routed256_sink2_top6() -> MoeSinkGateSelectKernelConfig {
        MoeSinkGateSelectKernelConfig {
            backends: vec!["vllm_triton"],
            gpu_name: "NVIDIA B200".to_string(),
            num_routed_experts: 256,
            num_shared_experts: 2,
            top_k: 6,
            logits_row_stride: 264,
            has_bias: true,
            has_global_scale: true,
            logits_dtype: DType::Fp32,
        }
    }

    /// A graph-padded call must land on a profiled row: every vLLM CUDA-graph
    /// capture size up to 2048 is a grid point, and the grid extends past it.
    #[test]
    fn grid_holds_every_cuda_graph_capture_size() {
        let grid = MoeSinkGateSelectSpec::sweep_grid(&routed256_sink2_top6());
        let axis = &grid.axes()[0];
        let capture = [1u32, 2, 4]
            .into_iter()
            .chain((8..=256).step_by(8))
            .chain((272..=2048).step_by(16));
        for size in capture {
            assert!(axis.contains(&(size as f64)), "capture size {size} missing");
        }
        assert_eq!(*axis.last().unwrap(), 16384.0);
        assert!(axis.len() <= 500);
    }

    /// Catches a payload that drops or renames a field the Python
    /// `MoeSinkGateSelectArgs` schema requires, or leaks an extra one.
    #[test]
    fn payload_matches_python_args() {
        let cfg = routed256_sink2_top6();
        let grid = MoeSinkGateSelectSpec::sweep_grid(&cfg);
        let payloads = MoeSinkGateSelectSpec::enumerate(&cfg, &grid, "vllm_triton");
        let fields = payloads[3].fields();
        let keys: Vec<_> = fields.keys().map(String::as_str).collect();
        assert_eq!(
            keys,
            [
                "backend",
                "has_bias",
                "has_global_scale",
                "logits_dtype",
                "logits_row_stride",
                "num_routed_experts",
                "num_shared_experts",
                "num_tokens",
                "top_k"
            ]
        );
        assert_eq!(fields["num_tokens"], 8);
        assert_eq!(fields["logits_row_stride"], 264);
        assert_eq!(fields["logits_dtype"], "fp32");
    }

    /// The kernel cannot compile a selected set that is not a power of two; a
    /// config that slipped past would JIT-profile a shape vLLM never runs.
    #[test]
    fn rejects_a_selected_set_the_kernel_cannot_span() {
        let mut cfg = routed256_sink2_top6();
        cfg.top_k = 5;
        let error = MoeSinkGateSelectSpec::validate_config(&cfg).unwrap_err();
        assert!(error.to_string().contains("power of two"), "{error}");
    }
}
