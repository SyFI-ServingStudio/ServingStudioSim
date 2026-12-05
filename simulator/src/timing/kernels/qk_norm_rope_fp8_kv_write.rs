//! Fused per-head q/k RMSNorm + NeoX RoPE + fp8 query quant + fp8 paged K/V
//! write over a GQA layer's packed `qkv` projection output. One launch replaces
//! q_norm, k_norm, RoPE, the query quant and the cache insert; the Python
//! `QkNormRopeFp8KvWriteArgs` dataclass owns the schema.
//!
//! The optional `rope_dim` / `shared_kv` select the shared-K/V MQA form: RoPE
//! on the leading `rope_dim` elements only, and one cached vector per KV head
//! (key and value source at once) instead of K and V planes. Unset they keep
//! the keys of the rows written before they existed.
//!
//! One axis, the row count -> `Cache1DLinear`.

use crate::timing::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::timing::cache::CacheKind;
use crate::timing::kernels::draft_rows::draft_row_axis;
use crate::timing::kernels::engine::{register_kernel, KernelSpec};
use crate::timing::sweep::SweepGrid;
use crate::timing::{Dim, KernelConfig, SweepCoords};

/// Rows past [`draft_row_axis`]'s 8192 for the shared-K/V form (prefill chunks).
const PREFILL_ROW_POINTS: [u32; 3] = [16384, 32768, 65536];

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct QkNormRopeFp8KvWriteKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub num_qo_heads: Dim,
    pub num_kv_heads: Dim,
    pub head_dim: Dim,
    pub page_size: u32,
    #[compute_dtype]
    pub input_dtype: DType,
    #[kv_dtype]
    pub kv_dtype: DType,
    /// Leading elements of each head RoPE rotates; unset = the whole head.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_dim: Option<u32>,
    /// One cached vector per KV head serves as key and value; unset = separate K/V.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared_kv: Option<bool>,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct QkNormRopeFp8KvWriteKernelInput {
    pub num_tokens: u32,
}

pub struct QkNormRopeFp8KvWriteSpec;

impl KernelSpec for QkNormRopeFp8KvWriteSpec {
    type Config = QkNormRopeFp8KvWriteKernelConfig;
    type Input = QkNormRopeFp8KvWriteKernelInput;

    const KIND: KernelKind = "qk_norm_rope_fp8_kv_write";

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        let mut rows = draft_row_axis();
        // The shared-K/V form runs on a target model's prefill chunks too.
        if config.shared_kv == Some(true) {
            rows.extend(PREFILL_ROW_POINTS.iter().map(|&n| f64::from(n)));
        }
        SweepGrid::new(vec![rows])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        // Absent values stay off the wire (Python `optional_arg`): equal to
        // head_dim / false they would key the same rows anyway.
        let rope_dim = config.rope_dim.filter(|&r| r != config.head_dim.get());
        let shared_kv = config.shared_kv.filter(|&shared| shared);
        grid.expand_1d(|num_tokens| {
            let payload = ArgsPayload::new()
                .with("backend", backend)
                .with("num_tokens", num_tokens as u32)
                .with("num_qo_heads", config.num_qo_heads.get())
                .with("num_kv_heads", config.num_kv_heads.get())
                .with("head_dim", config.head_dim.get())
                .with("page_size", config.page_size)
                .with("input_dtype", config.input_dtype.as_str())
                .with("kv_dtype", config.kv_dtype.as_str());
            let payload = match rope_dim {
                Some(r) => payload.with("rope_dim", r),
                None => payload,
            };
            match shared_kv {
                Some(shared) => payload.with("shared_kv", shared),
                None => payload,
            }
        })
    }
}

register_kernel!(QkNormRopeFp8KvWriteKernel, QkNormRopeFp8KvWriteSpec);

#[cfg(test)]
mod tests {
    use super::{QkNormRopeFp8KvWriteKernelConfig, QkNormRopeFp8KvWriteSpec};
    use crate::timing::bridge::DType;
    use crate::timing::kernels::draft_rows::DRAFT_ROW_AXIS;
    use crate::timing::kernels::engine::KernelSpec;

    /// Catches a payload that drops or renames a field of the Python args
    /// dataclass (the bridge would reject it, or read another row).
    #[test]
    fn enumerate_forwards_every_wire_field() {
        let cfg = QkNormRopeFp8KvWriteKernelConfig {
            backends: vec!["triton"],
            gpu_name: "NVIDIA B200".to_string(),
            num_qo_heads: 32.into(),
            num_kv_heads: 8.into(),
            head_dim: 128.into(),
            page_size: 16,
            input_dtype: DType::Bf16,
            kv_dtype: DType::Fp8E4m3,
            rope_dim: None,
            shared_kv: None,
        };
        let grid = QkNormRopeFp8KvWriteSpec::sweep_grid(&cfg);
        let payloads = QkNormRopeFp8KvWriteSpec::enumerate(&cfg, &grid, "triton");
        assert_eq!(payloads.len(), DRAFT_ROW_AXIS.len());
        let mut keys: Vec<_> = payloads[0].fields().keys().map(String::as_str).collect();
        keys.sort();
        assert_eq!(
            keys,
            [
                "backend",
                "head_dim",
                "input_dtype",
                "kv_dtype",
                "num_kv_heads",
                "num_qo_heads",
                "num_tokens",
                "page_size"
            ]
        );
    }

    /// Catches the shared-K/V form losing its optional fields on the wire, or
    /// emitting them when they equal their absent values (a second key for the
    /// rows already filled).
    #[test]
    fn shared_kv_fields_go_on_the_wire_only_when_set() {
        let mut cfg = QkNormRopeFp8KvWriteKernelConfig {
            backends: vec!["triton_shared_kv"],
            gpu_name: "NVIDIA B200".to_string(),
            num_qo_heads: 16.into(),
            num_kv_heads: 1.into(),
            head_dim: 256.into(),
            page_size: 16,
            input_dtype: DType::Bf16,
            kv_dtype: DType::Fp8E4m3,
            rope_dim: Some(64),
            shared_kv: Some(true),
        };
        let grid = QkNormRopeFp8KvWriteSpec::sweep_grid(&cfg);
        let payload = &QkNormRopeFp8KvWriteSpec::enumerate(&cfg, &grid, "triton_shared_kv")[0];
        assert_eq!(payload.fields()["rope_dim"], serde_json::json!(64));
        assert_eq!(payload.fields()["shared_kv"], serde_json::json!(true));
        cfg.rope_dim = Some(256);
        cfg.shared_kv = Some(false);
        let payload = &QkNormRopeFp8KvWriteSpec::enumerate(&cfg, &grid, "triton_shared_kv")[0];
        assert!(!payload.fields().contains_key("rope_dim"));
        assert!(!payload.fields().contains_key("shared_kv"));
        // Only the shared-K/V form gains the prefill rows.
        assert_eq!(grid.axes()[0].last(), Some(&65536.0));
        assert_eq!(
            QkNormRopeFp8KvWriteSpec::sweep_grid(&cfg).axes()[0].last(),
            Some(&8192.0)
        );
    }
}
