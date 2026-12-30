//! Gated DeltaNet fused causal-convolution fresh-prefill kernel.
//!
//! The cache uses the physical `(batch_size, sequence_length)` caller shape.
//! Power-of-two sequence lengths retain every previously accepted profile row,
//! while an explicit `L=9` point captures the measured first post-`BLOCK_M=8`
//! launch cliff. The rectangular sweep is capped at the checkpoint's 262,144
//! total tokens through `infeasible_mask`. `state_dtype` remains an explicit
//! profiler/cache key, but is not a standard KV capability axis.
//!
//! A row `(B, L)` is B equal fresh sequences, and backends cover them with
//! different launch shapes:
//!
//! - `vllm_triton` (vLLM `causal_conv1d_fn`) runs the whole varlen batch in one
//!   launch, program grid `Σ ceil(L_i / 8)`. A program costs its start plus its
//!   tokens, so unequal sequences of 8 tokens and up cost what one sequence of
//!   all their tokens does, and one-token decode sequences beside them add their
//!   own programs ([`GdnCausalConvPrefillSpec::price`]).
//! - `dao_channellast` (Dao-AILab causal-conv1d) has no varlen form that keeps
//!   final states, so it launches once per sequence and its `(B, L)` row is B
//!   launches.
//!
//! [`launches`] gives a batch's launches on a backend.

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::interp::LeafMetrics;
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, SweepGrid};
use crate::{Coords, Dim, KernelConfig, SweepCoords};

const MAX_TOTAL_TOKENS: u64 = 262_144;

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct GdnCausalConvPrefillKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub channels: Dim,
    pub kernel_size: Dim,
    #[compute_dtype]
    pub dtype: DType,
    pub state_dtype: DType,
    /// Element type of the filter when it differs from `dtype` (e.g. fp32 beside
    /// bf16 activations). Unset keys the rows measured
    /// with one dtype for both.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight_dtype: Option<DType>,
}

/// The sequences of one varlen launch.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct GdnCausalConvPrefillKernelInput {
    pub sequence_lengths: Vec<u32>,
    /// Running requests in the same launch, each a sequence of one token (an
    /// iteration with prefill and decode); absent when there are none.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub decode_rows: u32,
}

fn is_zero(value: &u32) -> bool {
    *value == 0
}

impl SweepCoords for GdnCausalConvPrefillKernelInput {
    /// Equal sequences are a row's own shape; others are placed at one sequence
    /// of all the launch's tokens.
    fn coords(&self) -> Coords {
        if let (0, Some(&first)) = (self.decode_rows, self.sequence_lengths.first()) {
            if self.sequence_lengths.iter().all(|&length| length == first) {
                return Coords::new([self.sequence_lengths.len() as f64, f64::from(first)]);
            }
        }
        Coords::new([1.0, self.prefill_tokens() + f64::from(self.decode_rows)])
    }

    fn coord_field_names() -> &'static [&'static str] {
        &["batch_size", "sequence_length"]
    }
}

impl GdnCausalConvPrefillKernelInput {
    fn prefill_tokens(&self) -> f64 {
        self.sequence_lengths.iter().map(|&length| f64::from(length)).sum()
    }
}

/// Whether `backend` issues one launch per sequence.
pub fn launches_per_sequence(backend: &str) -> bool {
    backend == "dao_channellast"
}

/// The launches that cover a batch: one varlen launch, or one per sequence
/// (`per_sequence`, [`launches_per_sequence`]), where a row of one-token
/// sequences already counts each one's launch.
pub fn launches(per_sequence: bool, sequence_lengths: Vec<u32>, decode_rows: u32) -> Vec<GdnCausalConvPrefillKernelInput> {
    let one = |sequence_lengths| GdnCausalConvPrefillKernelInput { sequence_lengths, decode_rows: 0 };
    if sequence_lengths.is_empty() {
        return Vec::new();
    }
    if !per_sequence {
        return vec![GdnCausalConvPrefillKernelInput { sequence_lengths, decode_rows }];
    }
    let decode = (decode_rows > 0).then(|| one(vec![1; decode_rows as usize]));
    decode.into_iter().chain(sequence_lengths.into_iter().map(|length| one(vec![length]))).collect()
}

pub struct GdnCausalConvPrefillSpec;

impl KernelSpec for GdnCausalConvPrefillSpec {
    type Config = GdnCausalConvPrefillKernelConfig;
    type Input = GdnCausalConvPrefillKernelInput;

    const KIND: KernelKind = "gdn_causal_conv_prefill";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::HeldOut);

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        let sequence_lengths =
            Axis::chain([Axis::pow2(0, 3), Axis::values([9]), Axis::pow2(4, 18)]);
        SweepGrid::new(vec![Axis::pow2(0, 8), sequence_lengths])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache2DLinear(Extrapolation::Product)
    }

    /// A one-token decode sequence is a program of its own that loads and saves
    /// the state, so decode rows cost their own row, `(decode_rows, 1)`, less the
    /// launch start both rows include, `(1, 1)`. Checked on B200 with 24,576
    /// channels and an fp32 filter: 512 decode rows beside 4096 prefill tokens
    /// are 206 us here and 226-235 us in the layer (`profiling/program_exec`);
    /// one sequence of 4608 tokens is 165. Most of the rest is not in any row: a
    /// decode sequence reads its stored state, a measured one starts from zero.
    /// The launch alone takes 202 us from zero and 219 with stored state, and
    /// 161 and 165 with 128 decode rows.
    fn price(
        _config: &Self::Config,
        input: &Self::Input,
        coords: &Coords,
        point: &mut impl FnMut(&Coords) -> LeafMetrics,
    ) -> LeafMetrics {
        if input.decode_rows == 0 {
            return point(coords);
        }
        let prefill = point(&Coords::new([1.0, input.prefill_tokens()]));
        let start = point(&Coords::new([1.0, 1.0]));
        let mut total = prefill;
        total.add(point(&Coords::new([f64::from(input.decode_rows), 1.0])));
        total.m.time_ms = (total.m.time_ms - start.m.time_ms).max(prefill.m.time_ms);
        total.m.energy_j = (total.m.energy_j - start.m.energy_j).max(prefill.m.energy_j);
        total
    }

    fn infeasible_mask(_config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        grid.expand_2d(|batch_size, sequence_length| {
            let batch_size = batch_size.round() as u64;
            let sequence_length = sequence_length.round() as u64;
            batch_size
                .checked_mul(sequence_length)
                .expect("GDN causal-convolution prefill sweep product must fit u64")
                > MAX_TOTAL_TOKENS
        })
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_2d(|batch_size, sequence_length| {
            let payload = ArgsPayload::new()
                .with("backend", backend)
                .with(
                    "batch_size",
                    u32::try_from(batch_size.round() as u64).expect("batch sweep must fit u32"),
                )
                .with(
                    "sequence_length",
                    u32::try_from(sequence_length.round() as u64)
                        .expect("sequence-length sweep must fit u32"),
                )
                .with("channels", config.channels.get())
                .with("kernel_size", config.kernel_size.get())
                .with("dtype", config.dtype.as_str())
                .with("state_dtype", config.state_dtype.as_str());
            match config.weight_dtype {
                Some(weight_dtype) => payload.with("weight_dtype", weight_dtype.as_str()),
                None => payload,
            }
        })
    }
}

register_kernel!(GdnCausalConvPrefillKernel, GdnCausalConvPrefillSpec);

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::{
        launches, GdnCausalConvPrefillKernelConfig, GdnCausalConvPrefillKernelInput,
        GdnCausalConvPrefillSpec, MAX_TOTAL_TOKENS,
    };
    use crate::bridge::DType;
    use crate::cache::interp::LeafMetrics;
    use crate::cache::{CacheKind, Extrapolation};
    use crate::kernels::engine::{KernelConfig, KernelSpec};
    use crate::{Coords, SlotInput, SweepCoords};
    use serde_json::Value;

    fn config() -> GdnCausalConvPrefillKernelConfig {
        GdnCausalConvPrefillKernelConfig {
            backends: vec!["torch", "vllm_triton"],
            gpu_name: "NVIDIA H200".to_string(),
            channels: 8192.into(),
            kernel_size: 4.into(),
            dtype: DType::Bf16,
            state_dtype: DType::Bf16,
            weight_dtype: None,
        }
    }

    #[test]
    fn config_identity_description_serde_and_dtype_tags_match_handoff() {
        let cfg = config();

        assert_eq!(GdnCausalConvPrefillSpec::KIND, "gdn_causal_conv_prefill");
        assert_eq!(
            GdnCausalConvPrefillSpec::profile_kind(),
            "gdn_causal_conv_prefill"
        );
        assert_eq!(cfg.backends(), &["torch", "vllm_triton"]);
        assert_eq!(cfg.gpu_name(), "NVIDIA H200");
        assert_eq!(cfg.channels, 8192);
        assert_eq!(cfg.kernel_size, 4);
        assert_eq!(cfg.dtype, DType::Bf16);
        assert_eq!(cfg.state_dtype, DType::Bf16);
        assert_eq!(cfg.compute_dtype(), Some(DType::Bf16));
        assert_eq!(cfg.kv_dtype(), None);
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

        let encoded = serde_json::to_value(&cfg).unwrap();
        let decoded: GdnCausalConvPrefillKernelConfig =
            serde_json::from_value(encoded.clone()).unwrap();
        assert_eq!(decoded, cfg);
        assert_eq!(serde_json::to_value(decoded).unwrap(), encoded);
    }

    fn launch(sequence_lengths: Vec<u32>, decode_rows: u32) -> GdnCausalConvPrefillKernelInput {
        GdnCausalConvPrefillKernelInput { sequence_lengths, decode_rows }
    }

    #[test]
    fn a_launch_is_its_own_row_when_equal_and_one_sequence_of_its_tokens_otherwise() {
        assert_eq!(&*launch(vec![17; 3], 0).coords(), &[3.0, 17.0]);
        assert_eq!(&*launch(vec![3, 65, 2], 0).coords(), &[1.0, 70.0]);
        assert_eq!(&*launch(vec![65, 65], 4).coords(), &[1.0, 134.0]);
        assert_eq!(GdnCausalConvPrefillKernelInput::coord_field_names(), &["batch_size", "sequence_length"]);
        let slot: SlotInput = launch(vec![65], 4).into();
        assert_eq!(serde_json::to_value(slot).unwrap(), serde_json::json!({"sequence_lengths": [65], "decode_rows": 4}));
        assert_eq!(serde_json::to_value(launch(vec![65], 0)).unwrap(), serde_json::json!({"sequence_lengths": [65]}));
    }

    #[test]
    fn a_per_sequence_backend_launches_each_sequence_and_a_varlen_one_once() {
        assert_eq!(launches(false, vec![65, 3], 4), [launch(vec![65, 3], 4)]);
        assert_eq!(launches(true, vec![65, 3], 4), [launch(vec![1; 4], 0), launch(vec![65], 0), launch(vec![3], 0)]);
        // Decode rows join a prefill's launch; alone they are another kernel's.
        assert!(launches(false, vec![], 4).is_empty() && launches(true, vec![], 4).is_empty());
    }

    #[test]
    fn decode_rows_add_their_own_programs_to_the_prefills_launch() {
        // Defect caught: decode rows priced as tokens of the prefill sequence.
        let price = |input: GdnCausalConvPrefillKernelInput| {
            let mut read = |at: &Coords| {
                let mut leaf = LeafMetrics::ZERO;
                // A start of 4, 2 a program, 1 a token.
                leaf.m.time_ms = (4.0 + 2.0 * at[0] * (at[1] / 8.0).ceil() + at[0] * at[1]) as f32;
                leaf
            };
            GdnCausalConvPrefillSpec::price(&config(), &input, &input.coords(), &mut read).m.time_ms
        };
        assert_eq!(price(launch(vec![64], 0)), 4.0 + 16.0 + 64.0);
        // The start is in both rows and in the launch once; `(1, 1)` also holds one decode program.
        assert_eq!(price(launch(vec![64], 32)), 4.0 + 16.0 + 64.0 + 31.0 * 3.0);
        assert_eq!(price(launch(vec![40, 24], 32)), price(launch(vec![64], 32)));
    }

    #[test]
    fn sweep_is_exactly_nine_by_twenty_physical_axes() {
        let grid = GdnCausalConvPrefillSpec::sweep_grid(&config());

        assert_eq!(grid.axes().len(), 2);
        assert_eq!(
            grid.axes()[0],
            [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0]
        );
        assert_eq!(
            grid.axes()[1],
            [
                1.0, 2.0, 4.0, 8.0, 9.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0,
                4096.0, 8192.0, 16_384.0, 32_768.0, 65_536.0, 131_072.0, 262_144.0,
            ]
        );
        assert_eq!(
            grid.axes()[1]
                .iter()
                .filter(|&&length| length == 9.0)
                .count(),
            1
        );
        assert_eq!(grid.axes()[0].len() * grid.axes()[1].len(), 180);
    }

    #[test]
    fn infeasible_mask_is_exactly_the_checkpoint_total_token_cap() {
        let cfg = config();
        let grid = GdnCausalConvPrefillSpec::sweep_grid(&cfg);
        let mask = GdnCausalConvPrefillSpec::infeasible_mask(&cfg, &grid);
        let sequence_axis = &grid.axes()[1];

        assert_eq!(mask.len(), 180);
        assert_eq!(mask.iter().filter(|&&masked| masked).count(), 36);
        assert_eq!(mask.iter().filter(|&&masked| !masked).count(), 144);
        for (batch_index, &batch) in grid.axes()[0].iter().enumerate() {
            for (length_index, &sequence_length) in sequence_axis.iter().enumerate() {
                assert_eq!(
                    mask[batch_index * sequence_axis.len() + length_index],
                    (batch as u64) * (sequence_length as u64) > MAX_TOTAL_TOKENS,
                    "B={batch} L={sequence_length}"
                );
            }
        }
        let length_9_index = sequence_axis
            .iter()
            .position(|&value| value == 9.0)
            .unwrap();
        for batch_index in 0..grid.axes()[0].len() {
            assert!(!mask[batch_index * sequence_axis.len()]);
            assert!(!mask[batch_index * sequence_axis.len() + length_9_index]);
        }
        assert!(!mask[19]); // B=1,L=262144 is exactly the cap.
        assert!(mask[39]); // B=2,L=262144 exceeds the cap.
        assert!(!mask[8 * 20 + 11]); // B=256,L=1024 is exactly the cap.
        assert!(mask[8 * 20 + 12]); // B=256,L=2048 exceeds the cap.
    }

    #[test]
    fn only_the_dao_backend_launches_per_sequence() {
        // A varlen backend priced per sequence would charge a launch per
        // request; a per-sequence backend priced as one launch would hide them.
        assert!(super::launches_per_sequence("dao_channellast"));
        assert!(!super::launches_per_sequence("vllm_triton"));
        assert!(!super::launches_per_sequence("torch"));
    }

    #[test]
    fn every_backend_uses_linear_2d_cache() {
        for backend in ["torch", "vllm_triton", "dao_channellast"] {
            assert_eq!(
                GdnCausalConvPrefillSpec::cache_kind(backend),
                CacheKind::Cache2DLinear(Extrapolation::Product)
            );
        }
    }

    #[test]
    fn enumerate_emits_exact_python_fields_and_backend_routing() {
        let cfg = config();
        let grid = GdnCausalConvPrefillSpec::sweep_grid(&cfg);
        let payloads = GdnCausalConvPrefillSpec::enumerate(&cfg, &grid, "vllm_triton");

        assert_eq!(payloads.len(), 180);
        let expected_names = BTreeSet::from([
            "backend",
            "batch_size",
            "channels",
            "dtype",
            "kernel_size",
            "sequence_length",
            "state_dtype",
        ]);
        for payload in &payloads {
            let names = payload
                .fields()
                .keys()
                .map(String::as_str)
                .collect::<BTreeSet<_>>();
            assert_eq!(names, expected_names);
            assert_eq!(payload.fields().len(), 7);
            assert_eq!(payload.backend(), Some("vllm_triton"));
            assert_eq!(payload.fields()["channels"], Value::from(8192_u32));
            assert_eq!(payload.fields()["kernel_size"], Value::from(4_u32));
            assert_eq!(payload.fields()["dtype"], Value::from("bf16"));
            assert_eq!(payload.fields()["state_dtype"], Value::from("bf16"));
        }
    }

    #[test]
    fn enumeration_is_physical_and_preserves_prior_rows_plus_nine_breakpoints() {
        let cfg = config();
        let grid = GdnCausalConvPrefillSpec::sweep_grid(&cfg);
        let mask = GdnCausalConvPrefillSpec::infeasible_mask(&cfg, &grid);
        let payloads = GdnCausalConvPrefillSpec::enumerate(&cfg, &grid, "vllm_triton");
        let cache_cells =
            grid.expand_2d(|batch, sequence_length| (batch as u64, sequence_length as u64));
        let mut feasible = BTreeSet::new();

        for ((payload, &masked), &(batch, sequence_length)) in
            payloads.iter().zip(&mask).zip(&cache_cells)
        {
            let payload_batch = payload.fields()["batch_size"].as_u64().unwrap();
            assert_eq!(payload_batch, batch);
            assert_eq!(
                payload.fields()["sequence_length"].as_u64().unwrap(),
                sequence_length
            );
            assert_eq!(
                masked,
                batch * sequence_length > MAX_TOTAL_TOKENS,
                "B={batch} L={sequence_length}"
            );
            if !masked {
                feasible.insert((batch, sequence_length));
            }
        }

        let prior_feasible = (0_u32..=8)
            .flat_map(|batch_log2| {
                (0_u32..=(18 - batch_log2))
                    .map(move |length_log2| (1_u64 << batch_log2, 1_u64 << length_log2))
            })
            .collect::<BTreeSet<_>>();
        assert_eq!(prior_feasible.len(), 135);
        assert!(prior_feasible.is_subset(&feasible));
        assert_eq!(feasible.len(), 144);
        let added = feasible
            .difference(&prior_feasible)
            .copied()
            .collect::<Vec<_>>();
        assert_eq!(
            added,
            [1_u64, 2, 4, 8, 16, 32, 64, 128, 256]
                .into_iter()
                .map(|batch| (batch, 9))
                .collect::<Vec<_>>()
        );

        // Row-major physical coordinates: B=1,L=128 and B=256,L=1024.
        assert_eq!(payloads[8].fields()["batch_size"], Value::from(1_u32));
        assert_eq!(
            payloads[8].fields()["sequence_length"],
            Value::from(128_u32)
        );
        assert_eq!(payloads[171].fields()["batch_size"], Value::from(256_u32));
        assert_eq!(
            payloads[171].fields()["sequence_length"],
            Value::from(1024_u32)
        );
        assert!(!mask[8]);
        assert!(!mask[171]);

        // Masked payloads remain their exact physical grid coordinates; no
        // synthetic guard shape is introduced during enumeration.
        assert_eq!(payloads[179].fields()["batch_size"], Value::from(256_u32));
        assert_eq!(
            payloads[179].fields()["sequence_length"],
            Value::from(262_144_u32)
        );
        assert!(mask[179]);
    }

    /// An fp32 filter beside bf16 activations keys its own rows; one dtype for
    /// both keeps the old keys.
    #[test]
    fn weight_dtype_reaches_the_profiler_only_when_it_differs() {
        let mut cfg = config();
        let first = |cfg: &_| {
            let grid = GdnCausalConvPrefillSpec::sweep_grid(cfg);
            GdnCausalConvPrefillSpec::enumerate(cfg, &grid, "vllm_triton")[0]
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
