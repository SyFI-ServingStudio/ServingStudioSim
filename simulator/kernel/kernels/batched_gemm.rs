//! Production-layout batched GEMMs: one cached perf model per
//! `(num_batches, n, k, dtype)` config.
//!
//! MLA Q absorption and V-up use separate kernel instances with singleton
//! backend lists and different static `(n, k)` dimensions. A grouped output
//! projection (`deepgemm_mxfp8_einsum_grouped_o_proj`) is one DeepGEMM MXFP8
//! einsum with `num_batches` = the rank's groups and `dtype = mxfp8_e4m3`
//! (both operands). This kind owns its Python profile
//! table and does not reuse `single_gemm` through `profile_kind()`.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind, INDEX_32BIT_ELEMENTS};
use crate::cache::CacheKind;
use crate::kernels::engine::{BackendGrid, Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct BatchedGemmKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub num_batches: Dim,
    pub n: Dim,
    pub k: Dim,
    #[compute_dtype]
    pub dtype: DType,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct BatchedGemmKernelInput {
    pub m: u32,
}

/// SGLang's grouped output projection picks its kernel by the row count
/// (`_apply_wo_a_bf16_matmul`, `srt/models/deepseek_v4.py`), so each phase is measured on
/// both sides of its changes: verify at 1|2 and 8|9 rows.
const O_PROJ_VERIFY: &str = "sglang_grouped_o_proj_verify";
const O_PROJ_VERIFY_ROWS: [u32; 8] = [1, 2, 8, 9, 16, 32, 64, 128];
const O_PROJ_PREFILL: &str = "sglang_grouped_o_proj_prefill";
const O_PROJ_PREFILL_ROWS: [u32; 5] = [1, 128, 512, 1024, 2048];
/// From here prefill runs a kernel that is not measured.
const O_PROJ_PREFILL_END: u64 = 4096;
/// vLLM multiplies up to two rows with a GEMV per head (`Fp8Gemv.MAX_TOKENS`) and more with `torch_bmm_head_weights`.
const HEAD_GEMV: &str = "vllm_cutedsl_head_gemv";
const HEAD_GEMV_ROWS: [u32; 2] = [1, 2];

pub struct BatchedGemmSpec;

impl KernelSpec for BatchedGemmSpec {
    type Config = BatchedGemmKernelConfig;
    type Input = BatchedGemmKernelInput;

    const KIND: KernelKind = "batched_gemm";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Rough);

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![Axis::chain([Axis::pow2(0, 4), Axis::token_axis()])])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    /// Activation in and bf16 product out.
    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        grid.too_large_to_profile(|cell| {
            cell[0] * f64::from(config.num_batches.get() * (config.k.get() * config.dtype.size_bytes() + config.n.get() * 2))
        })
    }

    fn backend_grid(config: &Self::Config, backend: &'static str) -> Option<BackendGrid> {
        let rows = match backend {
            O_PROJ_VERIFY => Axis::values(O_PROJ_VERIFY_ROWS),
            O_PROJ_PREFILL => Axis::values(O_PROJ_PREFILL_ROWS),
            HEAD_GEMV => Axis::values(HEAD_GEMV_ROWS),
            _ => return None,
        };
        let grid = SweepGrid::new(vec![rows]);
        let specs = Self::enumerate(config, &grid, backend);
        Some(BackendGrid::new(grid, &["m"], Self::cache_kind(backend), Vec::new(), specs))
    }

    /// These two layouts return a wrong product at 2^33 output elements and a right
    /// one at 2^32 (B200, 64 heads); the other MLA layouts are right at both.
    fn backend_runs(_config: &Self::Config, backend: &'static str, spec: &ArgsPayload) -> bool {
        match backend {
            "torch_mla_q_absorb_no_rope" | "torch_mla_v_up_unpadded" => {
                spec.uint("num_batches") * spec.uint("m") * spec.uint("n") <= INDEX_32BIT_ELEMENTS
            }
            O_PROJ_PREFILL => spec.uint("m") < O_PROJ_PREFILL_END,
            HEAD_GEMV => spec.uint("m") <= u64::from(HEAD_GEMV_ROWS[1]),
            _ => true,
        }
    }

    fn backend_limit(_config: &Self::Config, backend: &'static str) -> Option<String> {
        match backend {
            O_PROJ_PREFILL => Some(format!("prefill of {O_PROJ_PREFILL_END} rows or more runs another kernel, which is not measured")),
            HEAD_GEMV => Some(format!("{HEAD_GEMV} takes at most {} rows", HEAD_GEMV_ROWS[1])),
            _ => None,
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
                .with("num_batches", config.num_batches.get())
                .with("m", m as u32)
                .with("n", config.n.get())
                .with("k", config.k.get())
                .with("dtype", config.dtype.as_str())
        })
    }
}

register_kernel!(BatchedGemmKernel, BatchedGemmSpec);

#[cfg(test)]
mod tests {
    use super::{BatchedGemmKernelConfig, BatchedGemmKernelInput, BatchedGemmSpec};
    use crate::bridge::DType;
    use crate::cache::CacheKind;
    use crate::kernels::engine::{KernelConfig, KernelSpec};
    use crate::{Dim, SlotInput, SweepCoords};
    use serde_json::Value;

    const Q_BACKEND: &str = "torch_mla_q_absorb";
    const WO_A_BACKEND: &str = "deepgemm_mxfp8_einsum_grouped_o_proj";
    const V_BACKEND: &str = "torch_mla_v_up";

    fn local_heads() -> Dim {
        Dim::param("num_attention_heads", 64) / Dim::param("attn_tp", 1)
    }

    fn q_config() -> BatchedGemmKernelConfig {
        BatchedGemmKernelConfig {
            backends: vec![Q_BACKEND],
            gpu_name: "NVIDIA H200".to_string(),
            num_batches: local_heads(),
            n: Dim::param("kv_lora_rank", 512),
            k: Dim::param("qk_nope_head_dim", 192),
            dtype: DType::Bf16,
        }
    }

    fn v_config() -> BatchedGemmKernelConfig {
        BatchedGemmKernelConfig {
            backends: vec![V_BACKEND],
            gpu_name: "NVIDIA H200".to_string(),
            num_batches: local_heads(),
            n: Dim::param("v_head_dim", 256),
            k: Dim::param("kv_lora_rank", 512),
            dtype: DType::Bf16,
        }
    }

    /// A grouped output projection at TP4: 8 groups / 4 ranks = 2 local groups.
    fn wo_a_config() -> BatchedGemmKernelConfig {
        BatchedGemmKernelConfig {
            backends: vec![WO_A_BACKEND],
            gpu_name: "NVIDIA B200".to_string(),
            num_batches: Dim::param("o_groups", 8) / Dim::param("attn_tp", 4),
            n: Dim::param("o_lora_rank", 1024),
            k: Dim::param("o_group_k", 4096),
            dtype: DType::Mxfp8E4m3,
        }
    }

    /// Catches a grouped-projection payload that drifts from the Python
    /// `BatchedGemmArgs` wire form (mxfp8 dtype string, local group count),
    /// which would read as missing rows and silently JIT/extrapolate.
    #[test]
    fn wo_a_mxfp8_config_forwards_python_payload_and_uses_shared_grid() {
        let cfg = wo_a_config();
        assert_eq!(cfg.compute_dtype(), Some(DType::Mxfp8E4m3));
        assert_eq!(cfg.kv_dtype(), None);
        assert_eq!(
            BatchedGemmSpec::cache_kind(WO_A_BACKEND),
            CacheKind::Cache1DLinear
        );

        let grid = BatchedGemmSpec::sweep_grid(&cfg);
        assert_eq!(grid.axes()[0].len(), 72);
        assert!(BatchedGemmSpec::infeasible_mask(&cfg, &grid).is_empty());

        let payloads = BatchedGemmSpec::enumerate(&cfg, &grid, WO_A_BACKEND);
        assert_eq!(payloads.len(), 72);
        let last = payloads.last().unwrap();
        assert_eq!(last.backend(), Some(WO_A_BACKEND));
        assert_eq!(
            serde_json::to_value(last.fields()).unwrap(),
            serde_json::json!({
                "backend": WO_A_BACKEND,
                "num_batches": 2,
                "m": 1048576,
                "n": 1024,
                "k": 4096,
                "dtype": "mxfp8_e4m3",
            })
        );
    }

    #[test]
    fn q_and_v_configs_keep_layout_backends_and_shapes_separate() {
        let q = q_config();
        let v = v_config();

        assert_eq!(BatchedGemmSpec::KIND, "batched_gemm");
        assert_eq!(BatchedGemmSpec::profile_kind(), "batched_gemm");

        assert_eq!(q.backends(), &[Q_BACKEND]);
        assert_eq!(q.gpu_name(), "NVIDIA H200");
        assert_eq!(q.num_batches, 64);
        assert_eq!(q.n, 512);
        assert_eq!(q.k, 192);
        assert_eq!(q.dtype, DType::Bf16);

        assert_eq!(v.backends(), &[V_BACKEND]);
        assert_eq!(v.gpu_name(), "NVIDIA H200");
        assert_eq!(v.num_batches, 64);
        assert_eq!(v.n, 256);
        assert_eq!(v.k, 512);
        assert_eq!(v.dtype, DType::Bf16);
    }

    #[test]
    fn describe_config_preserves_rich_q_and_v_dims() {
        assert_eq!(
            q_config().describe_config(),
            serde_json::json!({
                "backends": [Q_BACKEND],
                "gpu_name": "NVIDIA H200",
                "num_batches": {
                    "value": 64,
                    "expression": "num_attention_heads/attn_tp",
                    "bindings": {"attn_tp": 1, "num_attention_heads": 64},
                },
                "n": {
                    "value": 512,
                    "expression": "kv_lora_rank",
                    "bindings": {"kv_lora_rank": 512},
                },
                "k": {
                    "value": 192,
                    "expression": "qk_nope_head_dim",
                    "bindings": {"qk_nope_head_dim": 192},
                },
                "dtype": "bf16",
            })
        );
        assert_eq!(
            v_config().describe_config(),
            serde_json::json!({
                "backends": [V_BACKEND],
                "gpu_name": "NVIDIA H200",
                "num_batches": {
                    "value": 64,
                    "expression": "num_attention_heads/attn_tp",
                    "bindings": {"attn_tp": 1, "num_attention_heads": 64},
                },
                "n": {
                    "value": 256,
                    "expression": "v_head_dim",
                    "bindings": {"v_head_dim": 256},
                },
                "k": {
                    "value": 512,
                    "expression": "kv_lora_rank",
                    "bindings": {"kv_lora_rank": 512},
                },
                "dtype": "bf16",
            })
        );
    }

    #[test]
    fn input_coords_and_slot_input_are_exactly_m() {
        let input = BatchedGemmKernelInput { m: 128 };

        assert_eq!(&*input.coords(), &[128.0]);
        assert_eq!(BatchedGemmKernelInput::coord_field_names(), &["m"]);

        let slot: SlotInput = input.into();
        assert_eq!(
            serde_json::to_value(slot).unwrap(),
            serde_json::json!({"m": 128})
        );
    }

    #[test]
    fn sweep_has_frozen_decode_and_prefill_coverage_and_empty_mask() {
        for cfg in [q_config(), v_config()] {
            let grid = BatchedGemmSpec::sweep_grid(&cfg);

            assert_eq!(grid.axes().len(), 1);
            assert_eq!(&grid.axes()[0][..6], &[1.0, 2.0, 4.0, 8.0, 16.0, 32.0]);
            assert_eq!(grid.axes()[0].last(), Some(&1_048_576.0));
            assert_eq!(grid.axes()[0].len(), 72);
        }
    }

    #[test]
    fn both_layout_backends_use_linear_1d_cache() {
        assert_eq!(
            BatchedGemmSpec::cache_kind(Q_BACKEND),
            CacheKind::Cache1DLinear
        );
        assert_eq!(
            BatchedGemmSpec::cache_kind(V_BACKEND),
            CacheKind::Cache1DLinear
        );
    }

    fn assert_first_payload(
        config: &BatchedGemmKernelConfig,
        backend: &'static str,
        expected_n: u32,
        expected_k: u32,
    ) {
        let grid = BatchedGemmSpec::sweep_grid(config);
        let payloads = BatchedGemmSpec::enumerate(config, &grid, backend);
        assert_eq!(payloads.len(), 72);

        let first = &payloads[0];
        let fields = first.fields();
        let field_names: Vec<&str> = fields.keys().map(String::as_str).collect();

        assert_eq!(
            field_names,
            ["backend", "dtype", "k", "m", "n", "num_batches"]
        );
        assert_eq!(fields.len(), 6);
        assert_eq!(fields.get("backend"), Some(&Value::from(backend)));
        assert_eq!(fields.get("num_batches"), Some(&Value::from(64_u32)));
        assert_eq!(fields.get("m"), Some(&Value::from(1_u32)));
        assert_eq!(fields.get("n"), Some(&Value::from(expected_n)));
        assert_eq!(fields.get("k"), Some(&Value::from(expected_k)));
        assert_eq!(fields.get("dtype"), Some(&Value::from("bf16")));
        assert_eq!(first.backend(), Some(backend));
    }

    #[test]
    fn q_and_v_enumeration_match_the_python_wire_schema() {
        assert_first_payload(&q_config(), Q_BACKEND, 512, 192);
        assert_first_payload(&v_config(), V_BACKEND, 256, 512);
    }

    #[test]
    fn dtype_tags_expose_compute_only_for_both_configs() {
        for cfg in [q_config(), v_config()] {
            assert_eq!(cfg.compute_dtype(), Some(DType::Bf16));
            assert_eq!(cfg.kv_dtype(), None);
        }
    }

    /// Catches a price for the kernel that SGLang switches to at 4,096 prefill rows, and a
    /// grid that interpolates between two of its kernels.
    #[test]
    fn grouped_o_proj_is_measured_around_its_kernel_changes() {
        let axis = |backend| BatchedGemmSpec::backend_grid(&wo_a_config(), backend).unwrap().grid.axes()[0].clone();
        assert_eq!(axis(super::O_PROJ_VERIFY)[..4], [1.0, 2.0, 8.0, 9.0]);
        assert_eq!(axis(super::O_PROJ_PREFILL).last(), Some(&2048.0));
        assert!(BatchedGemmSpec::backend_grid(&wo_a_config(), WO_A_BACKEND).is_none());

        let runs = |m: u32| {
            let grid = crate::sweep::SweepGrid::new(vec![vec![f64::from(m)]]);
            let spec = &BatchedGemmSpec::enumerate(&wo_a_config(), &grid, super::O_PROJ_PREFILL)[0];
            BatchedGemmSpec::backend_runs(&wo_a_config(), super::O_PROJ_PREFILL, spec)
        };
        assert!(runs(4095));
        assert!(!runs(4096));
    }
}
