//! Paged batch decode attention: FlashInfer's `trtllm_batch_decode_with_kv_cache`
//! (trtllm-gen) as vLLM's `FlashInferImpl.forward` calls it for the decode
//! requests of a step (vllm/v1/attention/backends/flashinfer.py). The step's
//! prefill requests are a separate call, `paged_attn_batch_prefill`.
//!
//! The kernel gives each (request, KV-head tile) one CTA column and splits the
//! request's KV range over up to `ceil(max_seq_len / 512)` CTAs, bounded by
//! `SMs / (ctas_y * batch)` (FlashInfer `fmhaKernels.cuh`, with `ctas_y =
//! q_heads / min(q_heads_per_kv, 8)`). The splits of the longest request run
//! in parallel only while the batch leaves SMs free, so its time is set by the
//! longest context while the batch is small and by the batch's total context
//! once it is large; batches that share `(batch_size, max_kv_len,
//! total_kv_len)` measured within about 10%.
//!
//! The cache axes are `(batch_size, max_kv_len, fill)`, with `fill` the share
//! of the other requests' room that their context fills past the one token a
//! decode reads at least: `(total - max - (batch - 1)) / ((batch - 1) * (max -
//! 1))`. The rows are canonical batches (one request at `max_kv_len`, the rest
//! sharing the remainder evenly), keyed by `(batch_size, max_kv_len,
//! total_kv_len)`. The batch axis holds every batch
//! where the split count steps and the edge of one CTA wave, so a step between
//! knots is never smeared.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel, sm_count};
use crate::sweep::{Axis, SweepGrid};
use crate::{Coords, Dim, KernelConfig, SweepCoords};

/// Query heads one CTA covers at most (trtllm-gen `mStepQ`).
const MAX_HEADS_PER_CTA: u32 = 8;
/// Batch knots past the split edges: the largest decode batches a step sees.
const BATCH_TAIL: [u32; 9] = [16, 24, 32, 48, 64, 96, 128, 192, 256];
/// Longest-context knots; the split is linear in the context between them,
/// and the cache extends that line past the last one.
const CONTEXT_KNOTS: [u32; 8] = [1, 256, 1024, 4096, 16384, 32768, 65536, 131072];
const FILL_KNOTS: [f64; 4] = [0.0, 0.25, 0.5, 1.0];
/// Most KV bytes the runner of both paged attention kinds builds a batch with
/// (`_MAX_KV_BYTES` in `profiling/runners/attention/paged_attn_batch_trtllm_gen.py`).
/// It refuses a larger one, so the two values must stay equal.
pub(crate) const MAX_KV_BYTES: f64 = (32u64 << 30) as f64;

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct PagedAttnBatchDecodeKernelConfig {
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
    /// Sliding window including the query token itself. Unset (`None`) means
    /// full causal attention (absent from serialized config and profiler keys
    /// so existing identities and profile rows are unchanged).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sliding_window: Option<u32>,
    /// Uniform query tokens per decode request (`q_len_per_req`). Unset (`None`)
    /// means 1-token decode (absent from serialized config and profiler keys so
    /// existing identities and profile rows are unchanged).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub q_len: Option<u32>,
}

impl PagedAttnBatchDecodeKernelConfig {
    /// CTA columns per request: query heads over the heads one CTA covers.
    fn ctas_per_request(&self) -> u32 {
        let group = self.num_qo_heads.get() / self.num_kv_heads.get();
        self.num_qo_heads.get() / group.min(MAX_HEADS_PER_CTA)
    }

    fn effective_q_len(&self) -> u32 {
        self.q_len.unwrap_or(1)
    }

    fn kv_bytes_per_token(&self) -> f64 {
        2.0 * f64::from(self.num_kv_heads.get() * self.head_dim.get())
            * f64::from(self.kv_dtype.size_bytes())
    }

    /// Context-length knots; identical to `CONTEXT_KNOTS` when `q_len` is 1,
    /// otherwise raised to at least `q_len` so every cell satisfies
    /// `max_kv_len >= q_len`.
    fn context_axis(&self) -> Vec<f64> {
        let base: &[u32] = &CONTEXT_KNOTS;
        let q = self.effective_q_len();
        if q == 1 {
            return Axis::values(base.iter().copied());
        }
        let mut knots: Vec<u32> = base.iter().map(|&k| k.max(q)).collect();
        knots.sort_unstable();
        knots.dedup();
        Axis::values(knots)
    }

    /// Batch knots: both sides of every step in the split count (each batch
    /// while it drops at every request) and of the one-wave edge, then the tail.
    /// FlashInfer reads the device's SM count (`fmhaKernels.cuh`
    /// `mMultiProcessorCount`).
    fn batch_axis(&self) -> Vec<f64> {
        let sms = sm_count(&self.gpu_name).expect("validate_config checks the SM count");
        let wave = (sms / self.ctas_per_request()).max(1);
        let splits = |batch: u32| (wave / batch).max(1);
        let mut knots: Vec<u32> = (1..=wave + 1)
            .filter(|&batch| {
                batch == 1
                    || splits(batch) != splits(batch - 1)
                    || (batch < wave && splits(batch) != splits(batch + 1))
            })
            .collect();
        knots.extend([wave, wave + 1]);
        knots.extend(BATCH_TAIL);
        knots.sort_unstable();
        knots.dedup();
        Axis::values(knots)
    }
}

/// The decode requests of one step.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct PagedAttnBatchDecodeKernelInput {
    /// Rows in the call; a FULL CUDA-graph replay counts its zero-length
    /// padding rows.
    pub batch_size: u32,
    /// Context of the longest request, its query token included.
    pub max_kv_len: u32,
    /// Context tokens summed over the batch.
    pub total_kv_len: u64,
}

impl PagedAttnBatchDecodeKernelInput {
    /// Share of the other requests' room their context fills past the one
    /// token each reads at least (up to `max_kv_len` each). Padding rows of a
    /// graph replay hold nothing and clamp to 0.
    fn fill(&self) -> f64 {
        if self.batch_size <= 1 || self.max_kv_len <= 1 {
            return 0.0;
        }
        let others = u64::from(self.batch_size - 1);
        let rest = self
            .total_kv_len
            .saturating_sub(u64::from(self.max_kv_len) + others) as f64;
        let room = others as f64 * f64::from(self.max_kv_len - 1);
        (rest / room).clamp(0.0, 1.0)
    }
}

impl SweepCoords for PagedAttnBatchDecodeKernelInput {
    fn coords(&self) -> Coords {
        Coords::new([
            f64::from(self.batch_size),
            f64::from(self.max_kv_len),
            self.fill(),
        ])
    }
    fn coord_field_names() -> &'static [&'static str] {
        &["batch_size", "max_kv_len", "fill"]
    }
}

/// Total context of the canonical batch at a grid cell.
fn total_kv_len_for_q(batch: f64, max_kv_len: f64, fill: f64, q_len: u32) -> u64 {
    let q = f64::from(q_len);
    let others = batch - 1.0;
    (max_kv_len + others * q + (fill * others * (max_kv_len - q).max(0.0)).round()) as u64
}

pub struct PagedAttnBatchDecodeSpec;

impl KernelSpec for PagedAttnBatchDecodeSpec {
    type Config = PagedAttnBatchDecodeKernelConfig;
    type Input = PagedAttnBatchDecodeKernelInput;

    const KIND: KernelKind = "paged_attn_batch_decode";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Rough);

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        sm_count(&config.gpu_name)?;
        anyhow::ensure!(
            config.num_kv_heads.get() > 0 && config.num_qo_heads.get() % config.num_kv_heads.get() == 0,
            "num_qo_heads must be a multiple of num_kv_heads, got {}/{}",
            config.num_qo_heads.get(),
            config.num_kv_heads.get()
        );
        if let Some(window) = config.sliding_window {
            anyhow::ensure!(
                window > 0,
                "sliding_window {window}: leave unset for full causal attention"
            );
        }
        if let Some(q_len) = config.q_len {
            anyhow::ensure!(
                q_len > 1,
                "q_len {q_len}: leave unset for 1-token decode; set only for q_len > 1"
            );
        }
        Ok(())
    }

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![
            config.batch_axis(),
            config.context_axis(),
            FILL_KNOTS.to_vec(),
        ])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache3DLinear(Extrapolation::Sum)
    }

    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        let per_token = config.kv_bytes_per_token();
        let q_len = config.effective_q_len();
        grid.expand_3d(|batch, max_kv_len, fill| {
            total_kv_len_for_q(batch, max_kv_len, fill, q_len) as f64 * per_token > MAX_KV_BYTES
        })
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        let q_len = config.effective_q_len();
        // A single request has no room to fill: its cells share one row.
        grid.expand_3d(|batch, max_kv_len, fill| {
            let mut payload = ArgsPayload::new()
                .with("backend", backend)
                .with("num_qo_heads", config.num_qo_heads.get())
                .with("num_kv_heads", config.num_kv_heads.get())
                .with("head_dim", config.head_dim.get())
                .with("q_dtype", config.q_dtype.as_str())
                .with("kv_dtype", config.kv_dtype.as_str())
                .with("o_dtype", config.o_dtype.as_str())
                .with("batch_size", batch as u32)
                .with("max_kv_len", max_kv_len as u32)
                .with(
                    "total_kv_len",
                    total_kv_len_for_q(batch, max_kv_len, fill, q_len),
                );
            if let Some(window) = config.sliding_window {
                payload = payload.with("sliding_window", window);
            }
            if let Some(q) = config.q_len {
                payload = payload.with("q_len", q);
            }
            payload
        })
    }
}

register_kernel!(PagedAttnBatchDecodeKernel, PagedAttnBatchDecodeSpec);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::engine::KernelConfig;
    use serde_json::Value;

    /// 24 query / 4 KV heads of dim 256, FP8 query over an FP8 cache.
    fn config() -> PagedAttnBatchDecodeKernelConfig {
        PagedAttnBatchDecodeKernelConfig {
            backends: vec!["flashinfer_trtllm_gen"],
            gpu_name: "NVIDIA B200".to_string(),
            num_qo_heads: 24.into(),
            num_kv_heads: 4.into(),
            head_dim: 256.into(),
            q_dtype: DType::Fp8E4m3,
            kv_dtype: DType::Fp8E4m3,
            o_dtype: DType::Bf16,
            sliding_window: None,
            q_len: None,
        }
    }

    #[test]
    fn batch_axis_follows_the_gpus_sm_count() {
        // Defect caught: another GPU's split steps placed at B200's 148 SMs.
        // Four CTAs a request: one wave is 33 requests on H200's 132 SMs, 37 on
        // B200.
        let cfg = PagedAttnBatchDecodeKernelConfig {
            gpu_name: "NVIDIA H200".to_string(),
            ..config()
        };
        let axis = cfg.batch_axis();
        assert!(
            [33.0, 34.0].iter().all(|batch| axis.contains(batch)),
            "{axis:?}"
        );
        assert!(
            ![37.0, 38.0].iter().any(|batch| axis.contains(batch)),
            "{axis:?}"
        );
        // A GPU without a recorded count is refused, not priced as a B200.
        let unknown = PagedAttnBatchDecodeKernelConfig {
            gpu_name: "NVIDIA A100".to_string(),
            ..config()
        };
        assert!(PagedAttnBatchDecodeSpec::validate_config(&unknown).is_err());
        assert!(PagedAttnBatchDecodeSpec::validate_config(&cfg).is_ok());
    }

    #[test]
    fn describe_config_lists_geometry_and_dtypes() {
        assert_eq!(
            config().describe_config(),
            serde_json::json!({
                "backends": ["flashinfer_trtllm_gen"], "gpu_name": "NVIDIA B200",
                "num_qo_heads": {"value": 24, "expression": null, "bindings": {}},
                "num_kv_heads": {"value": 4, "expression": null, "bindings": {}},
                "head_dim": {"value": 256, "expression": null, "bindings": {}},
                "q_dtype": "fp8_e4m3", "kv_dtype": "fp8_e4m3", "o_dtype": "bf16",
            })
        );
    }

    #[test]
    fn batch_axis_brackets_every_measured_split_step() {
        // Defect caught: a knot set that misses a split step. Measured on B200
        // with 24/4 heads, a one-long batch's time steps at 10, 13 and 19
        // requests and a uniform batch's at the 37 -> 38 wave edge; each step
        // needs knots on both sides.
        let axis = config().batch_axis();
        for batch in [
            1.0, 2.0, 8.0, 9.0, 10.0, 12.0, 13.0, 18.0, 19.0, 37.0, 38.0, 256.0,
        ] {
            assert!(axis.contains(&batch), "batch axis {axis:?} misses {batch}");
        }
        assert!(axis.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn batch_axis_follows_the_head_geometry() {
        // Defect caught: knots fixed to one model. With 8 query heads per KV
        // head and 8 KV heads a request takes 8 CTA columns, so one wave holds
        // 148 / 8 = 18 requests.
        let mut wide = config();
        wide.num_qo_heads = 64.into();
        wide.num_kv_heads = 8.into();
        let axis = wide.batch_axis();
        assert!(axis.contains(&18.0) && axis.contains(&19.0));
        assert!(!axis.contains(&37.0));
    }

    #[test]
    fn coords_project_to_batch_longest_and_fill() {
        // Defect caught: fill measured against the whole batch instead of the
        // other requests' room, or a lone request reading as anything but 0.
        // Four other requests, one token each plus half of 999 more.
        let input = PagedAttnBatchDecodeKernelInput {
            batch_size: 5,
            max_kv_len: 1000,
            total_kv_len: 1000 + 4 + 1998,
        };
        assert_eq!(&*input.coords(), &[5.0, 1000.0, 0.5]);
        let lone = PagedAttnBatchDecodeKernelInput {
            batch_size: 1,
            max_kv_len: 1000,
            total_kv_len: 1000,
        };
        assert_eq!(&*lone.coords(), &[1.0, 1000.0, 0.0]);
        // Zero-length graph padding clamps to the one-token batch.
        let padded = PagedAttnBatchDecodeKernelInput {
            batch_size: 8,
            max_kv_len: 1000,
            total_kv_len: 1003,
        };
        assert_eq!(padded.coords()[2], 0.0);
    }

    #[test]
    fn enumerate_round_trips_the_cell_through_the_input() {
        // Defect caught: a row whose (batch, max, total) projects back to a
        // different cell than the one it fills.
        let cfg = config();
        let grid = PagedAttnBatchDecodeSpec::sweep_grid(&cfg);
        let payloads = PagedAttnBatchDecodeSpec::enumerate(&cfg, &grid, "flashinfer_trtllm_gen");
        let cells = grid.expand_3d(|b, l, f| (b, l, f));
        assert_eq!(payloads.len(), cells.len());
        for (payload, (batch, max_kv_len, fill)) in payloads.iter().zip(cells) {
            let fields = payload.fields();
            let input = PagedAttnBatchDecodeKernelInput {
                batch_size: fields["batch_size"].as_u64().unwrap() as u32,
                max_kv_len: fields["max_kv_len"].as_u64().unwrap() as u32,
                total_kv_len: fields["total_kv_len"].as_u64().unwrap(),
            };
            let coords = input.coords();
            assert_eq!((coords[0], coords[1]), (batch, max_kv_len));
            if batch > 1.0 && max_kv_len > 1.0 {
                // Off by at most the half token the total rounds.
                let token = 1.0 / ((batch - 1.0) * (max_kv_len - 1.0));
                assert!(
                    (coords[2] - fill).abs() <= token / 2.0 + 1e-12,
                    "{batch} {max_kv_len} {fill}"
                );
            }
        }
        let fields = payloads[0].fields();
        assert_eq!(fields.len(), 10);
        assert_eq!(fields.get("q_dtype"), Some(&Value::from("fp8_e4m3")));
        assert_eq!(fields.get("o_dtype"), Some(&Value::from("bf16")));
    }

    #[test]
    fn mask_drops_only_batches_past_the_kv_cap() {
        let cfg = config();
        let grid = PagedAttnBatchDecodeSpec::sweep_grid(&cfg);
        let mask = PagedAttnBatchDecodeSpec::infeasible_mask(&cfg, &grid);
        let cells = grid.expand_3d(|b, l, f| (b, l, f));
        for (&masked, (batch, max_kv_len, fill)) in mask.iter().zip(cells) {
            let bytes = total_kv_len_for_q(batch, max_kv_len, fill, 1) as f64 * 2048.0;
            assert_eq!(masked, bytes > MAX_KV_BYTES);
        }
        assert!(mask.iter().any(|&m| m) && mask.iter().any(|&m| !m));
    }

    #[test]
    fn optional_sliding_window_and_q_len_key_only_when_set() {
        let base = config();
        assert!(PagedAttnBatchDecodeSpec::validate_config(&base).is_ok());
        assert!(serde_json::to_value(&base)
            .unwrap()
            .get("sliding_window")
            .is_none());
        assert!(serde_json::to_value(&base).unwrap().get("q_len").is_none());

        let mut swa_spec = PagedAttnBatchDecodeKernelConfig {
            backends: vec!["flashinfer_trtllm_gen"],
            gpu_name: "NVIDIA B200".to_string(),
            num_qo_heads: 8.into(),
            num_kv_heads: 1.into(),
            head_dim: 128.into(),
            q_dtype: DType::Bf16,
            kv_dtype: DType::Bf16,
            o_dtype: DType::Bf16,
            sliding_window: Some(512),
            q_len: Some(9),
        };
        assert!(PagedAttnBatchDecodeSpec::validate_config(&swa_spec).is_ok());
        let grid = PagedAttnBatchDecodeSpec::sweep_grid(&swa_spec);
        let payloads =
            PagedAttnBatchDecodeSpec::enumerate(&swa_spec, &grid, "flashinfer_trtllm_gen");
        let fields = payloads[0].fields();
        assert_eq!(fields.len(), 12);
        assert_eq!(fields.get("q_dtype"), Some(&Value::from("bf16")));
        assert_eq!(fields.get("kv_dtype"), Some(&Value::from("bf16")));
        assert_eq!(fields.get("sliding_window"), Some(&Value::from(512)));
        assert_eq!(fields.get("q_len"), Some(&Value::from(9)));
        // Every cell satisfies max_kv_len >= q_len and total_kv_len >= max_kv_len + (batch-1)*q_len.
        for payload in &payloads {
            let f = payload.fields();
            let b = f["batch_size"].as_u64().unwrap();
            let max_kv = f["max_kv_len"].as_u64().unwrap();
            let total_kv = f["total_kv_len"].as_u64().unwrap();
            assert!(max_kv >= 9);
            assert!(total_kv >= max_kv + (b - 1) * 9);
            assert!(total_kv <= b * max_kv);
        }

        // Canonicalization: explicit default values are rejected.
        swa_spec.sliding_window = Some(0);
        assert!(PagedAttnBatchDecodeSpec::validate_config(&swa_spec).is_err());
        swa_spec.sliding_window = None;
        swa_spec.q_len = Some(1);
        assert!(PagedAttnBatchDecodeSpec::validate_config(&swa_spec).is_err());
    }
}
