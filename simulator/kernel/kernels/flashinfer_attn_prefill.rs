//! FlashInfer prefill (causal) attention kernel: one cached perf model per
//! attention-dims config.
//!
//! Everything generic (build / eval / the `Probe` impl / for-backend loops)
//! lives in `kernels::engine::Kernel<S>`. This file declares the prefill-specific Config /
//! Input, the `KIND` wire string, and the `enumerate` body that lifts (config,
//! sweep coord, backend) to the on-wire `ArgsPayload`. The Python
//! `FlashinferAttnPrefillArgs` dataclass owns the matching schema.
//!
//! A launch is `(prefix_len, append_len)`: `append_len` new tokens after
//! `prefix_len` cached ones (0 is a fresh prefill); the Python runner derives
//! `q_len = append_len`, `kv_len = prefix_len + append_len`. Both are the grid's
//! axes: every pair is a shape that exists, so no lookup reads a cell with a
//! corner missing. The work `q * (k + q/2)` is linear in the prefix and
//! quadratic in the append, which the append axis follows with points at most
//! 1.5x apart above 128 tokens.
//!
//! `rect` is the non-causal sibling (`flashinfer_attn_rect.rs`).

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct FlashinferAttnPrefillKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub num_qo_heads: Dim,
    pub num_kv_heads: Dim,
    pub head_dim: Dim,
    #[compute_dtype]
    pub q_dtype: DType,
    #[kv_dtype]
    pub kv_dtype: DType,
    pub o_dtype: DType,
}

#[derive(SweepCoords, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct FlashinferAttnPrefillKernelInput {
    pub prefix_len: u32,
    pub append_len: u32,
}

pub struct FlashinferAttnPrefillSpec;

impl KernelSpec for FlashinferAttnPrefillSpec {
    type Config = FlashinferAttnPrefillKernelConfig;
    type Input = FlashinferAttnPrefillKernelInput;

    const KIND: KernelKind = "flashinfer_attn_prefill";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Rough);

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![
            Axis::chain([vec![0.0, 128.0, 512.0], Axis::pow2(10, 17)]),
            // The time dips and rises between 512 and 4096 tokens as the work
            // stops filling the GPU's blocks evenly.
            Axis::chain([
                Axis::values([1, 8, 32, 64]),
                Axis::arithmetic(128, 1024, 128),
                Axis::arithmetic(1024, 2048, 256),
                Axis::arithmetic(2048, 4096, 512),
                Axis::values([
                    6144, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 98304, 131072,
                ]),
            ]),
        ])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache2DLinear(Extrapolation::Product)
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_2d(|prefix_len, append_len| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_qo_heads", config.num_qo_heads.get())
                .with("num_kv_heads", config.num_kv_heads.get())
                .with("head_dim", config.head_dim.get())
                .with("q_dtype", config.q_dtype.as_str())
                .with("kv_dtype", config.kv_dtype.as_str())
                .with("o_dtype", config.o_dtype.as_str())
                .with("prefix_len", prefix_len as u32)
                .with("append_len", append_len as u32)
        })
    }
}

register_kernel!(FlashinferAttnPrefillKernel, FlashinferAttnPrefillSpec);

#[cfg(test)]
mod tests {
    use super::{
        FlashinferAttnPrefillKernelConfig, FlashinferAttnPrefillKernelInput,
        FlashinferAttnPrefillSpec,
    };
    use crate::bridge::DType;
    use crate::cache::{CacheKind, Extrapolation};
    use crate::kernels::engine::{KernelConfig, KernelSpec};
    use crate::SweepCoords;
    use serde_json::Value;

    fn config() -> FlashinferAttnPrefillKernelConfig {
        FlashinferAttnPrefillKernelConfig {
            backends: vec!["fa2", "fa3", "cudnn"],
            gpu_name: "H100".to_string(),
            num_qo_heads: 32.into(),
            num_kv_heads: 8.into(),
            head_dim: 128.into(),
            q_dtype: DType::Bf16,
            kv_dtype: DType::Bf16,
            o_dtype: DType::Bf16,
        }
    }

    #[test]
    fn config_identity_includes_backends_and_attention_dims() {
        let cfg = config();
        assert_eq!(cfg.backends, vec!["fa2", "fa3", "cudnn"]);
        assert_eq!(cfg.num_qo_heads, 32);
        assert_eq!(cfg.num_kv_heads, 8);
        assert_eq!(cfg.head_dim, 128);
        assert_eq!(cfg.q_dtype, DType::Bf16);
        assert_eq!(cfg.kv_dtype, DType::Bf16);
        assert_eq!(cfg.o_dtype, DType::Bf16);
    }

    #[test]
    fn describe_config_renders_tidy_field_list() {
        assert_eq!(
            config().describe_config(),
            serde_json::json!({
                "backends": ["fa2", "fa3", "cudnn"], "gpu_name": "H100",
                "num_qo_heads": {"value": 32, "expression": null, "bindings": {}},
                "num_kv_heads": {"value": 8, "expression": null, "bindings": {}},
                "head_dim": {"value": 128, "expression": null, "bindings": {}},
                "q_dtype": "bf16", "kv_dtype": "bf16", "o_dtype": "bf16",
            })
        );
    }

    #[test]
    fn the_axes_are_the_launch_itself() {
        let input: FlashinferAttnPrefillKernelInput =
            serde_json::from_str(r#"{"prefix_len":2048,"append_len":512}"#).unwrap();
        assert_eq!(&*input.coords(), &[2048.0, 512.0]);
        assert_eq!(FlashinferAttnPrefillKernelInput::coord_field_names(), ["prefix_len", "append_len"]);
    }

    #[test]
    fn config_deserializes_from_wire_json_for_kernel_query() {
        // `kernel-query` deserializes the whole config from JSON: backends arrive
        // as owned strings (leaked to `&'static str` via `de_backends`) and dtypes
        // as the snake_case wire literal (`"bf16"`, via DType's hand-written
        // `Deserialize`, NOT the variant `"Bf16"`). Confirm it builds a valid Config.
        let cfg: FlashinferAttnPrefillKernelConfig = serde_json::from_str(
            r#"{"backends":["fa2","fa3"],"gpu_name":"H200","num_qo_heads":32,
                "num_kv_heads":8,"head_dim":128,"q_dtype":"bf16","kv_dtype":"bf16",
                "o_dtype":"bf16"}"#,
        )
        .unwrap();
        assert_eq!(cfg.backends, vec!["fa2", "fa3"]);
        assert_eq!(cfg.gpu_name, "H200");
        assert_eq!(cfg.num_qo_heads, 32);
        assert_eq!(cfg.q_dtype, DType::Bf16);
    }

    #[test]
    fn cache_kind_is_two_dimensional_linear() {
        assert_eq!(
            FlashinferAttnPrefillSpec::cache_kind("fa2"),
            CacheKind::Cache2DLinear(Extrapolation::Product)
        );
    }

    #[test]
    fn every_grid_cell_is_a_launch_that_exists() {
        let grid = FlashinferAttnPrefillSpec::sweep_grid(&config());
        assert!(FlashinferAttnPrefillSpec::infeasible_mask(&config(), &grid).is_empty());
        let (prefix, append) = (&grid.axes()[0], &grid.axes()[1]);
        assert_eq!((prefix[0], prefix[prefix.len() - 1]), (0.0, 131072.0));
        assert_eq!((append[0], append[append.len() - 1]), (1.0, 131072.0));
        assert!(append.windows(2).filter(|pair| pair[0] > 128.0).all(|pair| pair[1] <= 1.5 * pair[0]));
    }

    #[test]
    fn enumerate_emits_payload_with_all_wire_fields() {
        let cfg = config();
        let grid = FlashinferAttnPrefillSpec::sweep_grid(&cfg);
        let payloads = FlashinferAttnPrefillSpec::enumerate(&cfg, &grid, "fa2");

        assert_eq!(payloads.len(), grid.axes()[0].len() * grid.axes()[1].len());
        let first = &payloads[0];
        let fields = first.fields();

        // Wire schema: { backend, num_qo_heads, num_kv_heads, head_dim, q_dtype,
        // kv_dtype, o_dtype, prefix_len, append_len } — must stay aligned with
        // Python FlashinferAttnPrefillArgs in
        // profiling/kernels/flashinfer_attn_prefill.py.
        assert_eq!(fields.len(), 9);
        assert_eq!(fields.get("backend"), Some(&Value::from("fa2")));
        assert_eq!(fields.get("num_qo_heads"), Some(&Value::from(32_u32)));
        assert_eq!(fields.get("num_kv_heads"), Some(&Value::from(8_u32)));
        assert_eq!(fields.get("head_dim"), Some(&Value::from(128_u32)));
        assert_eq!(fields.get("q_dtype"), Some(&Value::from("bf16")));
        assert_eq!(fields.get("kv_dtype"), Some(&Value::from("bf16")));
        assert_eq!(fields.get("o_dtype"), Some(&Value::from("bf16")));
        assert_eq!(fields.get("prefix_len"), Some(&Value::from(0_u32)));
        assert_eq!(fields.get("append_len"), Some(&Value::from(1_u32)));
        assert_eq!(first.backend(), Some("fa2"));
    }
}
