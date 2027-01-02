//! Single GEMM kernel: one cached perf model per `(n, k, dtype)` config.
//!
//! Everything generic (build / eval / the `Probe` impl /
//! for-backend loops) lives in `kernels::engine::Kernel<S>`. This file declares the
//! GEMM-specific Config / Input, the `KIND` wire string, and the `enumerate`
//! body that lifts (config, sweep coord, backend) to the on-wire
//! `ArgsPayload`. The Python `SingleGemmArgs` dataclass owns the schema.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{BackendGrid, Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct SingleGemmKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub n: Dim,
    pub k: Dim,
    #[compute_dtype]
    pub dtype: DType,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct SingleGemmKernelInput {
    pub m: u32,
}

pub struct SingleGemmSpec;

/// The most rows `flashinfer_cutedsl_bf16` takes: vLLM sends a larger product to
/// `F.linear`, and FlashInfer rejects it. `profiling/runners/gemm/flashinfer_bf16.py`
/// holds the same bound (`MAX_M`); `tests/test_l1_single_gemm.py` compares the two.
const CUTEDSL_BF16_M_MAX: u32 = 32;

/// `flashinfer_mxfp8` and `flashinfer_mxfp8_prequantized` take an activation of
/// fewer than this many elements (`m * k`): at 2^31 FlashInfer's CuTe-DSL MXFP8
/// GEMM reads outside its operands and the process dies.
/// On a B200 (FlashInfer 0.7.6.post1, k = 5120, n = 1152) m = 419,431 runs and
/// m = 419,584 dies, as a 32-bit offset of its last 128-row tile would.
/// The limit follows m * k: 131,072 x 25,600 x 6,144 runs, whose m * n is larger.
/// `profiling/runners/gemm/flashinfer_mxfp8.py` holds the same bound
/// (`MAX_ACTIVATION_ELEMENTS`); `tests/test_l1_single_gemm.py` compares the two.
const CUTEDSL_MXFP8_ACTIVATION_ELEMENTS: u64 = 2_147_483_648;

/// `sglang_triton_block32_fp8` takes at most this many elements in its activation
/// (`m * k`) and in its product (`m * n`): the Triton kernel offsets both with
/// 32-bit row times stride products (sglang/kernels/ops/gemm/fp8_kernel.py,
/// `_w8a8_block_fp8_matmul`), and past them the worker dies with an illegal address
/// (seen on a B200 at 524,288 x 25,600 x 6,144 and 1,048,576 x 5,120 x 15,360).
/// `profiling/runners/gemm/sglang_block32_fp8.py` holds the same bound
/// (`MAX_ELEMENTS`); `tests/test_l1_single_gemm.py` compares the two.
const SGLANG_TRITON_FP8_ELEMENTS: u64 = 2_147_483_648;

/// `m` axis of the backends FlashInfer tunes per hybrid token bucket
/// (`flashinfer_mxfp8*`'s `mm_mxfp8`, `flashinfer_fp8_tensor`'s `bmm_fp8`).
///
/// `get_hybrid_num_tokens_buckets` yields powers of two to 256, step 256 to
/// 2048, step 512 to 4096, then powers of two, and a runtime `m` maps UP to its
/// bucket (`map_to_hybrid_bucket_uncapped`), so the tactic is constant on each
/// `(b_prev, b]` and may switch between `b` and `b + 1`. Up to 65,536 the axis
/// measures every bucket `b` and `b + 1`, so linear interpolation never spans a
/// tactic switch, and the middle of the wide ones (tile-count steps inside one
/// tactic). From there to 1,048,576 it doubles.
fn hybrid_bucket_m_axis() -> Vec<u32> {
    let buckets = (0..=8)
        .map(|i| 1u32 << i)
        .chain((512..=2048).step_by(256))
        .chain((2560..=4096).step_by(512))
        .chain((13..=16).map(|i| 1u32 << i));
    let mut m: Vec<u32> = buckets
        .flat_map(|b| [b, b + 1])
        .chain((384..=2048).step_by(256))
        .chain((2304..=4096).step_by(512))
        .chain((4608..=8192).step_by(512))
        .chain([12_288, 24_576, 49_152])
        .chain((17..=20).map(|i| 1u32 << i))
        .collect();
    m.sort_unstable();
    m.dedup();
    m
}

/// `m` axis for `flashinfer_fp8_tensor`: the hybrid-bucket axis plus every
/// multiple of 64 up to 8192.
///
/// Its bucket winner is often a cuBLASLt or CUTLASS kernel whose tile count
/// steps with the actual `m`, not the bucket, so time inside one wide bucket is
/// a staircase (steps every 64-256 rows on B200). A step-8 scan of two
/// projection shapes cut the mean linear-interpolation error from 2.7-3.3%
/// (bucket points only) to 2.0%.
fn fp8_tensor_m_axis() -> Vec<u32> {
    let mut m = hybrid_bucket_m_axis();
    m.extend((64..=8192).step_by(64));
    m.sort_unstable();
    m.dedup();
    m
}

/// `m` axis of SGLang's BF16 linear inside a CUDA graph (`sglang_bf16_dispatch`, and
/// `sglang_fused_a_dispatch`, which is the same layer above 16 rows).
///
/// Up to 16 rows FlashInfer's kernel is tuned at 1, 2, 4, 8 and 16 and a runtime `m` takes the
/// next bucket's, so both ends of every bucket are measured. Above, `use_cutedsl_bf16_gemm`
/// (sglang/kernels/ops/gemm/cutedsl_bf16_gemm.py) hands the shape from SGLang's own kernel to
/// cuBLAS after 24, 40, 48, 64, 72, 128 or 512 rows, as `n` and `k` decide, and in that range may
/// take only an `m` that does not fill its last 16-row tile: the axis steps by 8 up to 128 and
/// has the first `m` past every limit.
fn sglang_bf16_m_axis() -> Vec<f64> {
    Axis::sorted([
        Axis::values([1, 2, 3, 4, 5, 8, 9, 16, 17]),
        Axis::arithmetic(24, 128, 8),
        Axis::values([25, 41, 49, 65, 73, 129, 513]),
        Axis::token_axis(),
    ])
}

impl KernelSpec for SingleGemmSpec {
    type Config = SingleGemmKernelConfig;
    type Input = SingleGemmKernelInput;

    const KIND: KernelKind = "single_gemm";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Rough);

    /// Dense decode routinely evaluates GEMMs below the shared token axis'
    /// m=32 floor, so 1..16 are measured too.
    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![Axis::chain([Axis::pow2(0, 4), Axis::token_axis()])])
    }

    /// The backends that change kernels at known rows are measured on both sides of them.
    fn backend_grid(config: &Self::Config, backend: &'static str) -> Option<BackendGrid> {
        let axis = match backend {
            "flashinfer_mxfp8" | "flashinfer_mxfp8_prequantized" => Axis::values(hybrid_bucket_m_axis()),
            "flashinfer_fp8_tensor" => Axis::values(fp8_tensor_m_axis()),
            "sglang_bf16_dispatch" | "sglang_fused_a_dispatch" => sglang_bf16_m_axis(),
            _ => return None,
        };
        let grid = SweepGrid::new(vec![axis]);
        let infeasible = Self::infeasible_mask(config, &grid);
        let rows = Self::enumerate(config, &grid, backend);
        Some(BackendGrid::new(grid, &["m"], Self::cache_kind(backend), infeasible, rows))
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    /// Activation in and bf16 product out.
    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        grid.too_large_to_profile(|cell| {
            cell[0] * f64::from(config.k.get() * config.dtype.size_bytes() + config.n.get() * 2)
        })
    }

    fn backend_runs(_config: &Self::Config, backend: &'static str, spec: &ArgsPayload) -> bool {
        let dim = |name: &str| spec.fields()[name].as_u64().expect("a u32");
        match backend {
            "flashinfer_cutedsl_bf16" => dim("m") <= u64::from(CUTEDSL_BF16_M_MAX),
            "flashinfer_mxfp8" | "flashinfer_mxfp8_prequantized" => dim("m") * dim("k") < CUTEDSL_MXFP8_ACTIVATION_ELEMENTS,
            "sglang_triton_block32_fp8" => dim("m") * dim("k").max(dim("n")) <= SGLANG_TRITON_FP8_ELEMENTS,
            _ => true,
        }
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_1d(|m| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("m", m as u32)
                .with("n", config.n.get())
                .with("k", config.k.get())
                .with("dtype", config.dtype.as_str())
        })
    }
}

register_kernel!(SingleGemmKernel, SingleGemmSpec);

#[cfg(test)]
mod tests {
    use super::{SingleGemmKernelConfig, SingleGemmKernelInput, SingleGemmSpec};
    use crate::bridge::DType;
    use crate::kernels::engine::{KernelConfig, KernelSpec};
    use crate::SweepCoords;
    use serde_json::Value;

    #[test]
    fn mxfp8_stops_where_flashinfer_reads_outside_its_operands() {
        let config = SingleGemmKernelConfig {
            backends: vec!["flashinfer_mxfp8", "deepgemm_mxfp8"],
            gpu_name: "NVIDIA B200".to_string(),
            n: 1152.into(),
            k: 5120.into(),
            dtype: DType::Mxfp8E4m3,
        };
        let runs = |backend, m: u32| {
            let args = crate::bridge::ArgsPayload::new().with("m", m).with("k", 5120);
            SingleGemmSpec::backend_runs(&config, backend, &args)
        };
        assert!(runs("flashinfer_mxfp8", 419_430) && !runs("flashinfer_mxfp8", 419_584));
        assert!(!runs("flashinfer_mxfp8_prequantized", 1 << 20) && runs("deepgemm_mxfp8", 1 << 20));
    }

    #[test]
    fn config_identity_includes_backend_and_shape() {
        let cfg = SingleGemmKernelConfig {
            backends: vec!["torch"],
            gpu_name: "H100".to_string(),
            n: 128.into(),
            k: 256.into(),
            dtype: DType::Fp16,
        };
        assert_eq!(cfg.backends, vec!["torch"]);
        assert_eq!(cfg.n, 128);
        assert_eq!(cfg.k, 256);
        assert_eq!(cfg.dtype, DType::Fp16);
    }

    #[test]
    fn describe_config_renders_tidy_field_list() {
        let cfg = SingleGemmKernelConfig {
            backends: vec!["torch"],
            gpu_name: "H100".to_string(),
            n: 8192.into(),
            k: 8192.into(),
            dtype: DType::Bf16,
        };
        assert_eq!(
            cfg.describe_config(),
            serde_json::json!({
                "backends": ["torch"], "gpu_name": "H100",
                "n": {"value": 8192, "expression": null, "bindings": {}},
                "k": {"value": 8192, "expression": null, "bindings": {}},
                "dtype": "bf16",
            })
        );

        let multi = SingleGemmKernelConfig {
            backends: vec!["torch", "triton"],
            gpu_name: "H100".to_string(),
            n: 8192.into(),
            k: 8192.into(),
            dtype: DType::Bf16,
        };
        assert_eq!(
            multi.describe_config(),
            serde_json::json!({
                "backends": ["torch", "triton"], "gpu_name": "H100",
                "n": {"value": 8192, "expression": null, "bindings": {}},
                "k": {"value": 8192, "expression": null, "bindings": {}},
                "dtype": "bf16",
            })
        );
    }

    /// Defect caught: the low-row GEMM offered at prefill sizes its engine sends elsewhere.
    #[test]
    fn only_the_cutedsl_bf16_backend_stops_at_32_rows() {
        let cfg = SingleGemmKernelConfig {
            backends: vec!["flashinfer_cutedsl_bf16", "torch_linear_vllm"],
            gpu_name: "NVIDIA B200".to_string(),
            n: 160.into(),
            k: 6144.into(),
            dtype: DType::Bf16,
        };
        let grid = SingleGemmSpec::sweep_grid(&cfg);
        let most_rows = |backend: &'static str| {
            SingleGemmSpec::enumerate(&cfg, &grid, backend)
                .iter()
                .filter(|cell| SingleGemmSpec::backend_runs(&cfg, backend, cell))
                .map(|cell| cell.fields()["m"].as_u64().unwrap())
                .max()
        };
        assert_eq!(most_rows("flashinfer_cutedsl_bf16"), Some(32));
        assert!(most_rows("torch_linear_vllm") > Some(8192));
    }

    #[test]
    fn the_sglang_triton_fp8_backend_stops_at_32_bit_offsets_of_either_side() {
        let backend = "sglang_triton_block32_fp8";
        let most_rows = |n: u32, k: u32| {
            let cfg = SingleGemmKernelConfig {
                backends: vec![backend],
                gpu_name: "NVIDIA B200".to_string(),
                n: n.into(),
                k: k.into(),
                dtype: DType::Fp8E4m3,
            };
            SingleGemmSpec::enumerate(&cfg, &SingleGemmSpec::sweep_grid(&cfg), backend)
                .iter()
                .filter(|cell| SingleGemmSpec::backend_runs(&cfg, backend, cell))
                .map(|cell| cell.fields()["m"].as_u64().unwrap())
                .max()
        };
        assert_eq!(most_rows(8192, 1280), Some(262_144));
        assert_eq!(most_rows(5120, 15360), Some(131_072));
    }

    /// The build asks `backend_runs` about every cell, those too large to
    /// profile included.
    #[test]
    fn a_tuned_backends_unmeasured_cells_keep_their_shape() {
        let backend = "flashinfer_mxfp8";
        let cfg = SingleGemmKernelConfig {
            backends: vec![backend],
            gpu_name: "NVIDIA B200".to_string(),
            n: 65536.into(),
            k: 65536.into(),
            dtype: DType::Fp8E4m3,
        };
        let own = SingleGemmSpec::backend_grid(&cfg, backend).unwrap();
        assert!(own.infeasible.contains(&true));
        // Panics where a cell has no arguments.
        let runs = own.specs.iter().filter(|args| SingleGemmSpec::backend_runs(&cfg, backend, args.as_ref().unwrap()));
        assert!(runs.count() > 0);
    }

    #[test]
    fn input_sweep_coords_flatten_m_field() {
        let input = SingleGemmKernelInput { m: 1024 };
        assert_eq!(&*input.coords(), &[1024.0]);
    }

    #[test]
    fn enumerate_emits_payload_with_all_wire_fields() {
        let cfg = SingleGemmKernelConfig {
            backends: vec!["torch"],
            gpu_name: "H100".to_string(),
            n: 4096.into(),
            k: 8192.into(),
            dtype: DType::Bf16,
        };
        let grid = SingleGemmSpec::sweep_grid(&cfg);
        let payloads = SingleGemmSpec::enumerate(&cfg, &grid, "torch");

        assert!(
            !payloads.is_empty(),
            "token sweep axis must yield at least one point"
        );
        let first = &payloads[0];
        let fields = first.fields();

        // Wire schema: { backend, m, n, k, dtype } — must stay aligned with
        // Python SingleGemmArgs in profiling/kernels/single_gemm.py.
        assert_eq!(fields.len(), 5);
        assert_eq!(fields.get("backend"), Some(&Value::from("torch")));
        assert_eq!(fields.get("n"), Some(&Value::from(4096_u32)));
        assert_eq!(fields.get("k"), Some(&Value::from(8192_u32)));
        assert_eq!(fields.get("dtype"), Some(&Value::from("bf16")));
        assert!(fields.get("m").and_then(Value::as_u64).is_some());
        assert_eq!(first.backend(), Some("torch"));
    }

    #[test]
    fn sweep_measures_decode_microbatches_before_the_shared_token_axis() {
        let cfg = SingleGemmKernelConfig {
            backends: vec!["torch"],
            gpu_name: "H100".to_string(),
            n: 4096.into(),
            k: 4096.into(),
            dtype: DType::Bf16,
        };

        let grid = SingleGemmSpec::sweep_grid(&cfg);

        assert_eq!(&grid.axes()[0][..6], &[1.0, 2.0, 4.0, 8.0, 16.0, 32.0]);
        assert_eq!(grid.axes()[0].len(), 72);
    }

    fn mxfp8_cfg() -> SingleGemmKernelConfig {
        SingleGemmKernelConfig {
            backends: vec!["flashinfer_mxfp8"],
            gpu_name: "NVIDIA B200".to_string(),
            n: 1792.into(),
            k: 5120.into(),
            dtype: DType::Mxfp8E4m3,
        }
    }

    /// The axis `backend` is measured on.
    fn axis(cfg: &SingleGemmKernelConfig, backend: &'static str) -> Vec<f64> {
        let own = SingleGemmSpec::backend_grid(cfg, backend).map(|own| own.grid);
        own.unwrap_or_else(|| SingleGemmSpec::sweep_grid(cfg)).axes()[0].clone()
    }

    /// FlashInfer rounds `m` up to its hybrid tuning bucket, so a tactic switch
    /// sits between bucket `b` and `b + 1`. Missing either side makes the
    /// linear cache interpolate across two different kernels.
    #[test]
    fn tuned_backends_are_measured_on_both_sides_of_every_bucket() {
        let cfg = mxfp8_cfg();
        for backend in ["flashinfer_mxfp8", "flashinfer_mxfp8_prequantized", "flashinfer_fp8_tensor"] {
            let axis = axis(&cfg, backend);
            for b in [
                1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 768, 1024, 1280, 1536, 1792, 2048, 2560,
                3072, 3584, 4096, 8192, 16_384, 32_768, 65_536,
            ] {
                assert!(axis.contains(&f64::from(b)), "{backend}: bucket {b} missing");
                assert!(axis.contains(&f64::from(b + 1)), "{backend}: first m past bucket {b} missing");
            }
            assert!(axis.windows(2).all(|w| w[0] < w[1]), "axis must be strictly increasing");
            assert_eq!(axis.last(), Some(&1_048_576.0));
        }
        let tensor = axis(&cfg, "flashinfer_fp8_tensor");
        assert!(tensor.windows(2).all(|w| w[0] >= 8192.0 || w[1] - w[0] <= 64.0));
    }

    #[test]
    fn sglangs_bf16_linear_is_measured_on_both_sides_of_every_switch() {
        let cfg = SingleGemmKernelConfig { backends: vec!["sglang_bf16_dispatch"], dtype: DType::Bf16, ..mxfp8_cfg() };
        for backend in ["sglang_bf16_dispatch", "sglang_fused_a_dispatch"] {
            let axis = axis(&cfg, backend);
            for last in [1, 2, 4, 8, 16, 24, 40, 48, 64, 72, 128, 512] {
                assert!(axis.contains(&f64::from(last)) && axis.contains(&f64::from(last + 1)), "{backend}: {last}");
            }
            assert!(axis.windows(2).all(|w| w[0] < w[1]), "axis must be strictly increasing");
        }
    }

    /// A backend's rows are the same whichever candidates stand beside it. They
    /// used to follow the list, so adding a candidate changed the price of the
    /// ones already there.
    #[test]
    fn a_backends_axis_does_not_depend_on_the_other_candidates() {
        let alone = mxfp8_cfg();
        let mixed = SingleGemmKernelConfig {
            backends: vec!["flashinfer_mxfp8", "deepgemm_mxfp8"],
            ..mxfp8_cfg()
        };
        for backend in ["flashinfer_mxfp8", "deepgemm_mxfp8"] {
            assert_eq!(axis(&alone, backend), axis(&mixed, backend), "{backend}");
        }
        assert_ne!(axis(&mixed, "flashinfer_mxfp8"), axis(&mixed, "deepgemm_mxfp8"));
    }

    #[test]
    fn mxfp8_enumerate_forwards_the_python_wire_schema() {
        let cfg = mxfp8_cfg();
        let grid = SingleGemmSpec::sweep_grid(&cfg);
        let payloads = SingleGemmSpec::enumerate(&cfg, &grid, "flashinfer_mxfp8");
        assert_eq!(payloads.len(), grid.axes()[0].len());
        let fields = payloads[0].fields();
        assert_eq!(fields.len(), 5);
        assert_eq!(fields.get("dtype"), Some(&Value::from("mxfp8_e4m3")));
        assert_eq!(fields.get("backend"), Some(&Value::from("flashinfer_mxfp8")));
    }
}
