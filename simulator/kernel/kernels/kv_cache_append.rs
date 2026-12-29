//! Paged KV-cache append: write newly produced K/V rows into cache slots.
//!
//! Static identity captures the physical write path (KV heads, key and value
//! head sizes, page size, input/cache dtypes, NHD/HND layout, and tensor/head
//! scale). `head_dim_v` is unset for ordinary attention (V as wide as K); it is
//! set when V is narrower than K (the `vllm_triton_diffkv` backend writes both
//! into one packed `[blocks, page, heads, head_dim + head_dim_v]` cache). Runtime is
//! the number of actual appended tokens, matching vLLM's use of
//! `slot_mapping.size(0)` rather than any CUDA-graph padded tensor length.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::CacheKind;
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel, sm_count};
use crate::sweep::{Axis, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct KvCacheAppendKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub num_kv_heads: Dim,
    /// Key head size.
    pub head_dim: Dim,
    /// Value head size when it differs from `head_dim`. Unset (and equal values)
    /// stay out of the identity and the profile args, so symmetric configs key
    /// the rows they keyed before the field existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_dim_v: Option<Dim>,
    pub block_size: u32,
    #[compute_dtype]
    pub input_dtype: DType,
    #[kv_dtype]
    pub kv_dtype: DType,
    pub cache_layout: String,
    pub scale_granularity: String,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct KvCacheAppendKernelInput {
    pub num_tokens: u32,
}

pub struct KvCacheAppendSpec;

impl KernelSpec for KvCacheAppendSpec {
    type Config = KvCacheAppendKernelConfig;
    type Input = KvCacheAppendKernelInput;

    const KIND: KernelKind = "kv_cache_append";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::HeldOut);

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        // Decode needs coverage below the shared token_axis's first point (32).
        // The launch is one CTA per token, of min(heads * head_dim, 512) threads
        // (vLLM `reshape_and_cache_flash`). Where only two of them fit on an SM
        // the time steps after 2 * SM tokens: by 1.1-1.5 us of 4 on H200 (264 ->
        // 265, 512 threads) and 1.6 us of 4.6 on B200 (296 -> 297, 512 threads
        // with an fp8 cache). Smaller launches are flat there. Later steps are not
        // bracketed: after 4 * SM tokens (about 1 us of 7.6, priced within 13%), and
        // after 5 * SM where 256-thread fp8 launches step (B200, 740 tokens: 25% high).
        let sms = sm_count(&config.gpu_name).expect("validate_config checks the SM count");
        SweepGrid::new(vec![Axis::sorted([
            Axis::pow2(0, 8),
            Axis::wave_edges(2 * sms, 1),
            Axis::token_axis(),
        ])])
    }

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        sm_count(&config.gpu_name).map(drop)
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        let head_dim_v = config
            .head_dim_v
            .as_ref()
            .map(Dim::get)
            .filter(|&v| v != config.head_dim.get());
        grid.expand_1d(|num_tokens| {
            let payload = ArgsPayload::new()
                .with("backend", backend)
                .with("num_kv_heads", config.num_kv_heads.get())
                .with("head_dim", config.head_dim.get())
                .with("block_size", config.block_size)
                .with("input_dtype", config.input_dtype.as_str())
                .with("kv_dtype", config.kv_dtype.as_str())
                .with("cache_layout", config.cache_layout.clone())
                .with("scale_granularity", config.scale_granularity.clone())
                .with("num_tokens", num_tokens as u32);
            match head_dim_v {
                Some(v) => payload.with("head_dim_v", v),
                None => payload,
            }
        })
    }
}

register_kernel!(KvCacheAppendKernel, KvCacheAppendSpec);

#[cfg(test)]
mod tests {
    use super::{KvCacheAppendKernelConfig, KvCacheAppendKernelInput, KvCacheAppendSpec};
    use crate::bridge::DType;
    use crate::cache::CacheKind;
    use crate::kernels::engine::{KernelConfig, KernelSpec};
    use crate::SweepCoords;
    use serde_json::Value;

    fn config() -> KvCacheAppendKernelConfig {
        KvCacheAppendKernelConfig {
            backends: vec!["vllm_cuda"],
            gpu_name: "NVIDIA H200".to_string(),
            num_kv_heads: 8.into(),
            head_dim: 128.into(),
            head_dim_v: None,
            block_size: 16,
            input_dtype: DType::Bf16,
            kv_dtype: DType::Bf16,
            cache_layout: "NHD".to_string(),
            scale_granularity: "tensor".to_string(),
        }
    }

    #[test]
    fn config_identity_describes_the_physical_write_path() {
        assert_eq!(
            config().describe_config(),
            serde_json::json!({
                "backends": ["vllm_cuda"], "gpu_name": "NVIDIA H200",
                "num_kv_heads": {"value": 8, "expression": null, "bindings": {}},
                "head_dim": {"value": 128, "expression": null, "bindings": {}},
                "block_size": 16, "input_dtype": "bf16", "kv_dtype": "bf16",
                "cache_layout": "NHD", "scale_granularity": "tensor",
            })
        );
    }

    #[test]
    fn input_is_the_actual_append_count() {
        let input = KvCacheAppendKernelInput { num_tokens: 64 };
        assert_eq!(&*input.coords(), &[64.0]);
        assert_eq!(
            KvCacheAppendKernelInput::coord_field_names(),
            &["num_tokens"]
        );
    }

    #[test]
    fn grid_covers_decode_and_prefill_sizes() {
        let grid = KvCacheAppendSpec::sweep_grid(&config());
        assert_eq!(grid.axes().len(), 1);
        assert_eq!(&grid.axes()[0][..5], &[1.0, 2.0, 4.0, 8.0, 16.0]);
        assert!(grid.axes()[0].contains(&32.0));
        // Two 512-thread CTAs per SM: 132 SMs on H200, 148 on B200.
        assert!(grid.axes()[0].windows(2).any(|pair| pair == [264.0, 265.0]));
        let b200 = KvCacheAppendSpec::sweep_grid(&KvCacheAppendKernelConfig { gpu_name: "NVIDIA B200".into(), ..config() });
        assert!(b200.axes()[0].windows(2).any(|pair| pair == [296.0, 297.0]));
        assert!(!b200.axes()[0].contains(&264.0));
        assert!(grid.axes()[0].contains(&2048.0));
        assert_eq!(
            KvCacheAppendSpec::cache_kind("vllm_cuda"),
            CacheKind::Cache1DLinear
        );
    }

    #[test]
    fn enumerate_matches_python_args_exactly() {
        let cfg = config();
        let grid = KvCacheAppendSpec::sweep_grid(&cfg);
        let payload = &KvCacheAppendSpec::enumerate(&cfg, &grid, "vllm_cuda")[0];
        let fields = payload.fields();
        assert_eq!(fields.len(), 9);
        assert_eq!(fields.get("backend"), Some(&Value::from("vllm_cuda")));
        assert_eq!(fields.get("num_kv_heads"), Some(&Value::from(8_u32)));
        assert_eq!(fields.get("head_dim"), Some(&Value::from(128_u32)));
        assert!(!fields.contains_key("head_dim_v"));
        assert_eq!(fields.get("block_size"), Some(&Value::from(16_u32)));
        assert_eq!(fields.get("input_dtype"), Some(&Value::from("bf16")));
        assert_eq!(fields.get("kv_dtype"), Some(&Value::from("bf16")));
        assert_eq!(fields.get("cache_layout"), Some(&Value::from("NHD")));
        assert_eq!(
            fields.get("scale_granularity"),
            Some(&Value::from("tensor"))
        );
        assert_eq!(fields.get("num_tokens"), Some(&Value::from(1_u32)));
    }

    #[test]
    fn asymmetric_value_head_reaches_the_payload() {
        // A V dim dropped or copied from K here would look up symmetric rows.
        let cfg = KvCacheAppendKernelConfig {
            backends: vec!["vllm_triton_diffkv"],
            num_kv_heads: 1.into(),
            head_dim: 192.into(),
            head_dim_v: Some(128.into()),
            block_size: 32,
            ..config()
        };
        let grid = KvCacheAppendSpec::sweep_grid(&cfg);
        let payload = &KvCacheAppendSpec::enumerate(&cfg, &grid, "vllm_triton_diffkv")[0];
        let fields = payload.fields();
        assert_eq!(fields.get("head_dim"), Some(&Value::from(192_u32)));
        assert_eq!(fields.get("head_dim_v"), Some(&Value::from(128_u32)));
        assert_eq!(
            fields.get("backend"),
            Some(&Value::from("vllm_triton_diffkv"))
        );
    }

    #[test]
    fn a_value_head_equal_to_the_key_head_keys_like_an_unset_one() {
        // Spelled-out symmetric K/V must hit the rows keyed without the field.
        let cfg = KvCacheAppendKernelConfig {
            head_dim_v: Some(128.into()),
            ..config()
        };
        let grid = KvCacheAppendSpec::sweep_grid(&cfg);
        let payload = &KvCacheAppendSpec::enumerate(&cfg, &grid, "vllm_cuda")[0];
        assert!(!payload.fields().contains_key("head_dim_v"));
    }
}
