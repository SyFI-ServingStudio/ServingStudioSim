//! Gated DeltaNet fused causal-convolution decode kernel.
//!
//! The convolution geometry and dtypes are static config identity, and so is a
//! speculative step's tokens per request (`tokens_per_request`, the accepted
//! token plus drafts: the kernel's varlen verify form). Decode batch size is the
//! sole physical runtime interpolation axis. `state_dtype` remains
//! an explicit profiler/cache key, but is not a standard KV capability axis.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::kernels::gdn_recurrent_decode::{decode_batch_axis, verify_tokens_per_request};
use crate::sweep::SweepGrid;
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct GdnCausalConvDecodeKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub channels: Dim,
    pub kernel_size: Dim,
    #[compute_dtype]
    pub dtype: DType,
    pub state_dtype: DType,
    /// Element type of the filter when it differs from `dtype` (fp32 beside bf16
    /// activations in GLM-5.3-Flash and Kimi-K3.1). Unset keys the rows measured
    /// with one dtype for both.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight_dtype: Option<DType>,
    /// Tokens per request of a speculative (MTP verify) step. Unset, or 1, is
    /// one-token decode and keys the rows it keyed before the field existed; q > 1
    /// adds the profile arg `num_tokens = q · batch_size`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens_per_request: Option<Dim>,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct GdnCausalConvDecodeKernelInput {
    pub batch_size: u32,
}

pub struct GdnCausalConvDecodeSpec;

impl KernelSpec for GdnCausalConvDecodeSpec {
    type Config = GdnCausalConvDecodeKernelConfig;
    type Input = GdnCausalConvDecodeKernelInput;

    const KIND: KernelKind = "gdn_causal_conv_decode";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::HeldOut);

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![decode_batch_axis(config.tokens_per_request.as_ref())])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        let per_request = verify_tokens_per_request(config.tokens_per_request.as_ref());
        grid.expand_1d(|batch_size| {
            let mut payload = ArgsPayload::new()
                .with("backend", backend)
                .with("batch_size", batch_size as u32)
                .with("channels", config.channels.get())
                .with("kernel_size", config.kernel_size.get())
                .with("dtype", config.dtype.as_str())
                .with("state_dtype", config.state_dtype.as_str());
            if let Some(q) = per_request {
                payload = payload.with("num_tokens", batch_size as u32 * q);
            }
            match config.weight_dtype {
                Some(weight_dtype) => payload.with("weight_dtype", weight_dtype.as_str()),
                None => payload,
            }
        })
    }
}

register_kernel!(GdnCausalConvDecodeKernel, GdnCausalConvDecodeSpec);

#[cfg(test)]
mod tests {
    use super::{
        GdnCausalConvDecodeKernelConfig, GdnCausalConvDecodeKernelInput, GdnCausalConvDecodeSpec,
    };
    use crate::bridge::DType;
    use crate::cache::CacheKind;
    use crate::kernels::engine::{KernelConfig, KernelSpec};
    use crate::sweep::Axis;
    use crate::{SlotInput, SweepCoords};
    use serde_json::Value;

    fn config() -> GdnCausalConvDecodeKernelConfig {
        GdnCausalConvDecodeKernelConfig {
            backends: vec!["torch", "vllm_triton"],
            gpu_name: "NVIDIA H200".to_string(),
            channels: 8192.into(),
            kernel_size: 4.into(),
            dtype: DType::Bf16,
            state_dtype: DType::Bf16,
            weight_dtype: None,
            tokens_per_request: None,
        }
    }

    #[test]
    fn config_identity_and_description_match_the_python_handoff() {
        let cfg = config();

        assert_eq!(GdnCausalConvDecodeSpec::KIND, "gdn_causal_conv_decode");
        assert_eq!(
            GdnCausalConvDecodeSpec::profile_kind(),
            "gdn_causal_conv_decode"
        );
        assert_eq!(cfg.backends(), &["torch", "vllm_triton"]);
        assert_eq!(cfg.gpu_name(), "NVIDIA H200");
        assert_eq!(cfg.channels, 8192);
        assert_eq!(cfg.kernel_size, 4);
        assert_eq!(cfg.dtype, DType::Bf16);
        assert_eq!(cfg.state_dtype, DType::Bf16);
        assert_eq!(
            cfg.describe_config(),
            serde_json::json!({
                "backends": ["torch", "vllm_triton"],
                "gpu_name": "NVIDIA H200",
                "channels": {"value": 8192, "expression": null, "bindings": {}},
                "kernel_size": {"value": 4, "expression": null, "bindings": {}},
                "dtype": "bf16",
                "state_dtype": "bf16",
            })
        );
    }

    #[test]
    fn dtype_tag_exposes_compute_but_not_state_as_kv() {
        let cfg = config();

        assert_eq!(cfg.compute_dtype(), Some(DType::Bf16));
        assert_eq!(cfg.kv_dtype(), None);
    }

    #[test]
    fn input_coords_field_names_serde_and_slot_payload_are_exact() {
        let input = GdnCausalConvDecodeKernelInput { batch_size: 32 };

        assert_eq!(&*input.coords(), &[32.0]);
        assert_eq!(
            GdnCausalConvDecodeKernelInput::coord_field_names(),
            &["batch_size"]
        );
        let slot: SlotInput = input.clone().into();
        assert_eq!(
            serde_json::to_value(slot).unwrap(),
            serde_json::json!({"batch_size": 32})
        );

        let round_trip: GdnCausalConvDecodeKernelInput =
            serde_json::from_value(serde_json::to_value(input).unwrap()).unwrap();
        assert_eq!(&*round_trip.coords(), &[32.0]);
    }

    #[test]
    fn sweep_is_exactly_the_frozen_batch_axis_without_mask() {
        let cfg = config();
        let grid = GdnCausalConvDecodeSpec::sweep_grid(&cfg);

        assert_eq!(grid.axes().len(), 1);
        assert_eq!(
            grid.axes()[0],
            [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0]
        );
        assert!(GdnCausalConvDecodeSpec::infeasible_mask(&cfg, &grid).is_empty());
    }

    #[test]
    fn every_backend_uses_linear_1d_cache() {
        for backend in ["torch", "vllm_triton"] {
            assert_eq!(
                GdnCausalConvDecodeSpec::cache_kind(backend),
                CacheKind::Cache1DLinear
            );
        }
    }

    #[test]
    fn enumerate_emits_exact_python_fields_and_production_values() {
        let cfg = config();
        let grid = GdnCausalConvDecodeSpec::sweep_grid(&cfg);
        let payloads = GdnCausalConvDecodeSpec::enumerate(&cfg, &grid, "vllm_triton");

        assert_eq!(payloads.len(), 9);
        for payload in &payloads {
            let names: Vec<&str> = payload.fields().keys().map(String::as_str).collect();
            assert_eq!(
                names,
                [
                    "backend",
                    "batch_size",
                    "channels",
                    "dtype",
                    "kernel_size",
                    "state_dtype",
                ]
            );
            assert_eq!(payload.fields().len(), 6);
            assert_eq!(payload.backend(), Some("vllm_triton"));
        }

        let first = payloads[0].fields();
        assert_eq!(first.get("backend"), Some(&Value::from("vllm_triton")));
        assert_eq!(first.get("batch_size"), Some(&Value::from(1_u32)));
        assert_eq!(first.get("channels"), Some(&Value::from(8192_u32)));
        assert_eq!(first.get("kernel_size"), Some(&Value::from(4_u32)));
        assert_eq!(first.get("dtype"), Some(&Value::from("bf16")));
        assert_eq!(first.get("state_dtype"), Some(&Value::from("bf16")));
        assert_eq!(payloads[8].fields()["batch_size"], Value::from(256_u32));
    }

    #[test]
    fn config_serde_round_trip_preserves_backends_dimensions_and_dtypes() {
        let encoded = serde_json::to_value(config()).unwrap();
        let decoded: GdnCausalConvDecodeKernelConfig =
            serde_json::from_value(encoded.clone()).unwrap();

        assert_eq!(decoded, config());
        assert_eq!(serde_json::to_value(decoded).unwrap(), encoded);
    }

    /// A verify config (q tokens per request) must reach the profiler as
    /// `num_tokens = q · batch_size`; q = 1 must keep the one-token rows' keys.
    #[test]
    fn verify_tokens_per_request_emits_num_tokens_and_q1_keeps_old_keys() {
        let mut cfg = config();
        cfg.tokens_per_request = Some(4.into());
        let grid = GdnCausalConvDecodeSpec::sweep_grid(&cfg);
        let payloads = GdnCausalConvDecodeSpec::enumerate(&cfg, &grid, "vllm_triton");
        let batches: Vec<f64> = grid.axes()[0].clone();
        assert_eq!(
            batches,
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0]
        );
        assert_eq!(payloads[2].fields()["batch_size"], Value::from(3_u32));
        assert_eq!(payloads[2].fields()["num_tokens"], Value::from(12_u32));

        cfg.tokens_per_request = Some(1.into());
        let grid = GdnCausalConvDecodeSpec::sweep_grid(&cfg);
        assert_eq!(grid.axes()[0], Axis::pow2(0, 8));
        let one = GdnCausalConvDecodeSpec::enumerate(&cfg, &grid, "vllm_triton");
        assert!(!one[3].fields().contains_key("num_tokens"));
    }

    /// An fp32 filter beside bf16 activations keys its own rows; one dtype for
    /// both keeps the old keys.
    #[test]
    fn weight_dtype_reaches_the_profiler_only_when_it_differs() {
        let mut cfg = config();
        let first = |cfg: &_| {
            let grid = GdnCausalConvDecodeSpec::sweep_grid(cfg);
            GdnCausalConvDecodeSpec::enumerate(cfg, &grid, "vllm_triton")[0]
                .fields()
                .clone()
        };
        assert!(!first(&cfg).contains_key("weight_dtype"));
        assert!(cfg.describe_config().get("weight_dtype").is_none());
        cfg.weight_dtype = Some(DType::Fp32);
        assert_eq!(first(&cfg)["weight_dtype"], Value::from("fp32"));
        assert_eq!(cfg.describe_config()["weight_dtype"], "fp32");
    }
}
