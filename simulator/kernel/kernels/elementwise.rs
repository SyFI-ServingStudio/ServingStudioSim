//! Element-wise kernel: a generic byte-level fan-in elementwise/reduce, modeled
//! as one cached perf curve per `(input_bytes_per_token, output_bytes_per_token)`
//! config, swept over `num_tokens`.
//!
//! Everything generic (build / eval / the `Probe` impl /
//! for-backend loops) lives in `kernels::engine::Kernel<S>`. This file declares the
//! element-wise Config / Input, the `KIND` wire string, and the `enumerate`
//! body that lifts (config, sweep coord, backend) to the on-wire `ArgsPayload`.
//! The Python `ElementwiseArgs` dataclass owns the schema.
//!
//! Shape split: this mirrors `ref/profile/elementwise/elementwise_triton.py`,
//! whose DB is keyed by *total* `(input_size_bytes, output_size_bytes)`. The
//! byte footprint scales linearly with the token count, so the static identity
//! is the per-token byte rate (`input_bytes_per_token`, `output_bytes_per_token`
//! — the fan-in ratio is therefore config-stable), and the runtime sweep axis is
//! `num_tokens`. `enumerate` folds rate × num_tokens into the total-byte wire
//! payload, so the Python runner side stays keyed by total bytes (matching the
//! reference) while the Rust cache interpolates over tokens (`Cache1DLinear`).

use crate::bridge::{de_backends, ArgsPayload, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{KernelSpec, OffGrid, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ElementwiseKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub input_bytes_per_token: Dim,
    pub output_bytes_per_token: Dim,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct ElementwiseKernelInput {
    pub num_tokens: u32,
}

pub struct ElementwiseSpec;

/// First point of `Axis::token_axis()`, the grid's lower edge.
const MIN_GRID_TOKENS: u32 = 32;

/// The backends that run one eager torch TensorIterator op.
const EAGER_TORCH: [&str; 2] = ["torch", "torch_vllm"];

/// Bytes the profiler counts for `tokens`: input plus output.
fn total_bytes(config: &ElementwiseKernelConfig, tokens: u32) -> u64 {
    (config.input_bytes_per_token.get() as u64 + config.output_bytes_per_token.get() as u64)
        * tokens as u64
}

impl KernelSpec for ElementwiseSpec {
    type Config = ElementwiseKernelConfig;
    type Input = ElementwiseKernelInput;

    const KIND: KernelKind = "elementwise";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::ByInput(Self::off_grid);

    /// The eager torch op reduces whole output-sized chunks of the input, or
    /// widens every element 2, 4 or 8 times; it has no op for another ratio.
    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        let (input, output) = (
            config.input_bytes_per_token.get(),
            config.output_bytes_per_token.get(),
        );
        let widens = input > 0 && [2, 4, 8].iter().any(|times| input * times == output);
        for backend in config.backends.iter().filter(|name| EAGER_TORCH.contains(name)) {
            anyhow::ensure!(
                input % output == 0 || widens,
                "elementwise backend {backend} cannot read {input} bytes and write {output} \
                 bytes a token: the input must be a multiple of the output, or 1/2, 1/4 or 1/8 of it"
            );
        }
        Ok(())
    }

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![Axis::token_axis()])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    /// Input plus output, all this kernel allocates.
    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        grid.too_large_to_profile(|cell| total_bytes(config, cell[0] as u32) as f64)
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_1d(|num_tokens| {
            let tokens = num_tokens as u64;
            ArgsPayload::new()
                .with("backend", backend)
                .with(
                    "input_size_bytes",
                    config.input_bytes_per_token.get() as u64 * tokens,
                )
                .with(
                    "output_size_bytes",
                    config.output_bytes_per_token.get() as u64 * tokens,
                )
        })
    }
}

impl ElementwiseSpec {
    /// Below the grid the kernel is launch-bound: it costs the smallest
    /// point. Above it the copy holds the largest point's bandwidth. Checked
    /// against B200 rows measured at 1..16 and 2^17..2^24 tokens.
    fn off_grid(
        config: &<Self as KernelSpec>::Config,
        _grid: &SweepGrid,
        input: &<Self as KernelSpec>::Input,
        _backend: &'static str,
    ) -> OffGrid<<Self as KernelSpec>::Input> {
        if input.num_tokens < MIN_GRID_TOKENS {
            OffGrid::Edge
        } else {
            OffGrid::Bandwidth(total_bytes(config, input.num_tokens) as f64)
        }
    }
}

register_kernel!(ElementwiseKernel, ElementwiseSpec);

#[cfg(test)]
mod tests {
    use super::{
        ElementwiseKernelConfig, ElementwiseKernelInput, ElementwiseSpec, MIN_GRID_TOKENS,
    };
    use crate::cache::CacheKind;
    use crate::kernels::engine::{KernelConfig, KernelSpec, OffGrid};
    use crate::sweep::Axis;
    use crate::SweepCoords;
    use serde_json::Value;

    fn config() -> ElementwiseKernelConfig {
        // MoE-activation-style fan-in 2 (2N -> N): 8192 in / 4096 out per token.
        ElementwiseKernelConfig {
            backends: vec!["triton"],
            gpu_name: "H100".to_string(),
            input_bytes_per_token: 8192.into(),
            output_bytes_per_token: 4096.into(),
        }
    }

    #[test]
    fn config_identity_includes_backend_and_byte_rates() {
        let cfg = config();
        assert_eq!(cfg.backends, vec!["triton"]);
        assert_eq!(cfg.input_bytes_per_token, 8192);
        assert_eq!(cfg.output_bytes_per_token, 4096);
    }

    #[test]
    fn describe_config_renders_tidy_field_list() {
        assert_eq!(
            config().describe_config(),
            serde_json::json!({
                "backends": ["triton"], "gpu_name": "H100",
                "input_bytes_per_token": {"value": 8192, "expression": null, "bindings": {}},
                "output_bytes_per_token": {"value": 4096, "expression": null, "bindings": {}},
            })
        );
    }

    #[test]
    fn input_sweep_coords_flatten_num_tokens() {
        let input = ElementwiseKernelInput { num_tokens: 1024 };
        assert_eq!(&*input.coords(), &[1024.0]);
    }

    #[test]
    fn cache_kind_is_one_dimensional_linear() {
        assert_eq!(
            ElementwiseSpec::cache_kind("triton"),
            CacheKind::Cache1DLinear
        );
    }

    #[test]
    fn enumerate_folds_byte_rate_times_tokens_into_total_bytes() {
        let cfg = config();
        let grid = ElementwiseSpec::sweep_grid(&cfg);
        let payloads = ElementwiseSpec::enumerate(&cfg, &grid, "triton");

        assert!(
            !payloads.is_empty(),
            "token sweep axis must yield at least one point"
        );
        let first = &payloads[0];
        let fields = first.fields();

        // Wire schema: { backend, input_size_bytes, output_size_bytes } — must
        // stay aligned with Python ElementwiseArgs in
        // profiling/kernels/elementwise.py. num_tokens / per-token rates are
        // Rust-side only; the wire carries the folded TOTAL bytes.
        assert_eq!(fields.len(), 3);
        assert_eq!(fields.get("backend"), Some(&Value::from("triton")));
        // First token-axis point is 32 (see Axis::token_axis): 8192*32, 4096*32.
        assert_eq!(
            fields.get("input_size_bytes"),
            Some(&Value::from(8192_u64 * 32))
        );
        assert_eq!(
            fields.get("output_size_bytes"),
            Some(&Value::from(4096_u64 * 32))
        );
        assert_eq!(first.backend(), Some("triton"));
    }

    fn off_grid(num_tokens: u32) -> OffGrid<ElementwiseKernelInput> {
        ElementwiseSpec::off_grid(&config(), &ElementwiseSpec::sweep_grid(&config()), &ElementwiseKernelInput { num_tokens }, "triton")
    }

    #[test]
    fn min_grid_tokens_is_the_token_axis_lower_edge() {
        assert_eq!(Axis::token_axis()[0], f64::from(MIN_GRID_TOKENS));
    }

    #[test]
    fn below_the_grid_costs_the_smallest_point() {
        assert!(matches!(off_grid(1), OffGrid::Edge));
        assert!(matches!(off_grid(16), OffGrid::Edge));
    }

    #[test]
    fn above_the_grid_scales_by_total_bytes() {
        // 8192 + 4096 bytes per token.
        assert!(
            matches!(off_grid(1 << 20), OffGrid::Bandwidth(b) if b == 12288.0 * f64::from(1u32 << 20))
        );
    }

    #[test]
    fn a_cell_past_one_gpus_memory_is_infeasible() {
        let mut huge = config();
        huge.input_bytes_per_token = (2u32 << 20).into();
        let grid = ElementwiseSpec::sweep_grid(&huge);
        let mask = ElementwiseSpec::infeasible_mask(&huge, &grid);
        // 2 MiB + 4 KiB per token: 16,000 tokens fit in 32 GiB, 16,384 do not.
        for (tokens, too_large) in grid.axes()[0].iter().zip(mask) {
            assert_eq!(too_large, *tokens > 16_000.0, "{tokens} tokens");
        }
        assert!(ElementwiseSpec::infeasible_mask(
            &config(),
            &ElementwiseSpec::sweep_grid(&config())
        )
        .iter()
        .all(|&m| !m));
    }
}
