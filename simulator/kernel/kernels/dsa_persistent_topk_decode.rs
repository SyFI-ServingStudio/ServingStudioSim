//! DSA persistent decode top-k kernel.
//!
//! The cache stays on physical `(batch_size, context_len)` coordinates. The
//! context points follow the config's `top_k` ([`context_points`]).
//!
//! `next_n` is a config identity valid at every positive verify width, not a
//! sweep axis: it raises the minimum measurable context to the group's first row
//! and scales the padded logits allocation, and the physical coordinates stay
//! batch/context.
//!
//! The `max_ragged` workload (request b holds `context_len - b` logits, top-512)
//! was measured on its own grid, which brackets the top-k and radix cliffs of
//! that selection width. The other workloads share one rule for the context
//! points, from the selection width ([`context_points`]).

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::kernels::sparse_indexer_topk::{runs_rows, validate_next_n};
use crate::sweep::{Axis, SweepGrid, MAX_PROFILE_ALLOCATION_BYTES};
use crate::{Dim, KernelConfig, SweepCoords};

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct DsaPersistentTopkDecodeKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub next_n: u32,
    pub max_model_len: Dim,
    pub top_k: u32,
    pub logits_row_stride: Dim,
    #[compute_dtype]
    pub logits_dtype: DType,
    pub index_dtype: String,
    pub context_mode: String,
}

#[derive(Clone, SweepCoords, serde::Serialize, serde::Deserialize)]
pub struct DsaPersistentTopkDecodeKernelInput {
    pub batch_size: u32,
    pub context_len: u32,
}

/// The context points of a selection of `top_k`. A row of at most `top_k` logits
/// is taken whole and one logit more starts the selection; rows past 8192 and
/// past 32768 logits run another path. The time steps at each of these, so each
/// has its neighbors on the axis (B200: 3.0 to 7.1 us from 2048 to 2049 at top
/// 2048, 15.5 to 24.0 us from 8192 to 8193). The points between them avoid the
/// powers of two, where the time dips by 13-15% (B200 job 1134).
fn context_points(top_k: u32) -> Vec<f64> {
    let mut points = vec![0, 128, top_k - 1, top_k, top_k + 1];
    points.extend([600, 1100, 1700, 2500, 3300, 3800, 4800, 6500].into_iter().filter(|&n| n > top_k + 1));
    points.extend([
        8191, 8192, 8193, 16384, 32767, 32768, 32769, 65536, 131072, 262144, 524288, 1048576,
    ]);
    Axis::values(points)
}

/// Context mode whose request b holds `context_len - b` valid logits.
const MAX_RAGGED_CONTEXT_MODE: &str = "max_ragged";
const MAX_RAGGED_BATCH_AXIS: [u32; 9] = [1, 2, 4, 8, 16, 32, 64, 128, 256];
const MAX_RAGGED_CONTEXT_AXIS: [u32; 21] = [
    0, 1, 128, 511, 512, 513, 1024, 2048, 4096, 8191, 8192, 8193, 16384, 32767, 32768, 32769,
    65536, 131072, 262144, 524288, 1048576,
];

pub struct DsaPersistentTopkDecodeSpec;

impl KernelSpec for DsaPersistentTopkDecodeSpec {
    type Config = DsaPersistentTopkDecodeKernelConfig;
    type Input = DsaPersistentTopkDecodeKernelInput;

    const KIND: KernelKind = "dsa_persistent_topk_decode";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Rough);

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        if config.context_mode == MAX_RAGGED_CONTEXT_MODE {
            return SweepGrid::new(vec![
                Axis::values(MAX_RAGGED_BATCH_AXIS),
                Axis::values(MAX_RAGGED_CONTEXT_AXIS),
            ]);
        }
        SweepGrid::new(vec![
            Axis::values([
                1, 2, 4, 8, 12, 15, 16, 17, 23, 24, 31, 32, 33, 39, 46, 48, 64, 65, 66, 67, 92, 96,
                127, 128, 129, 130, 131, 132, 133, 197, 198, 199, 255, 256,
            ]),
            context_points(config.top_k),
        ])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        // Top-k runs over `batch_size` rows of `context_len` logits each, so the
        // work is the product of the axes.
        CacheKind::Cache2DLinear(Extrapolation::Product)
    }

    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        let min_context_len = f64::from(config.next_n.saturating_sub(1));
        let max_model_len = f64::from(config.max_model_len.get());
        // The runner allocates the full padded logits block, whose row width is
        // `logits_row_stride` regardless of the context actually used — so the
        // cost is set by the batch, and raising the stride to 1M raises it
        // everywhere on the grid.
        let padded_row_bytes = f64::from(config.logits_row_stride.get())
            * f64::from(DType::Fp32.size_bytes())
            * f64::from(config.next_n);
        grid.expand_2d(|batch_size, context_len| {
            context_len < min_context_len
                || context_len > max_model_len
                || batch_size * padded_row_bytes > MAX_PROFILE_ALLOCATION_BYTES
        })
    }

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        anyhow::ensure!(
            (130..=8189).contains(&config.top_k),
            "the context points bracket a top_k between 128 and 8191 (the next path switch), not {}",
            config.top_k
        );
        validate_next_n(config.next_n)
    }

    fn backend_runs(config: &Self::Config, backend: &'static str, spec: &ArgsPayload) -> bool {
        runs_rows(backend, config.next_n, spec)
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_2d(|batch_size, context_len| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("batch_size", batch_size as u32)
                .with("context_len", context_len as u32)
                .with("next_n", config.next_n)
                .with("max_model_len", config.max_model_len.get())
                .with("top_k", config.top_k)
                .with("logits_row_stride", config.logits_row_stride.get())
                .with("logits_dtype", config.logits_dtype.as_str())
                .with("index_dtype", config.index_dtype.clone())
                .with("context_mode", config.context_mode.clone())
        })
    }
}

register_kernel!(DsaPersistentTopkDecodeKernel, DsaPersistentTopkDecodeSpec);

#[cfg(test)]
mod tests {
    use super::{
        DsaPersistentTopkDecodeKernelConfig, DsaPersistentTopkDecodeKernelInput,
        DsaPersistentTopkDecodeSpec,
    };
    use crate::bridge::DType;
    use crate::cache::{CacheKind, Extrapolation};
    use crate::kernels::engine::{KernelConfig, KernelSpec};
    use crate::kernels::sparse_indexer_topk::COOPERATIVE_BACKEND;
    use crate::{Dim, SlotInput, SweepCoords};
    use serde_json::Value;

    const TORCH_BACKEND: &str = "torch";
    const VLLM_BACKEND: &str = "vllm_cuda";
    const BATCH_AXIS: &[f64] = &[
        1.0, 2.0, 4.0, 8.0, 12.0, 15.0, 16.0, 17.0, 23.0, 24.0, 31.0, 32.0, 33.0, 39.0, 46.0, 48.0,
        64.0, 65.0, 66.0, 67.0, 92.0, 96.0, 127.0, 128.0, 129.0, 130.0, 131.0, 132.0, 133.0, 197.0,
        198.0, 199.0, 255.0, 256.0,
    ];
    const CONTEXT_AXIS: &[f64] = &[
        0.0, 128.0, 2047.0, 2048.0, 2049.0, 2500.0, 3300.0, 3800.0, 4800.0, 6500.0, 8191.0, 8192.0,
        8193.0, 16384.0, 32767.0, 32768.0, 32769.0, 65536.0, 131072.0, 262144.0, 524288.0, 1048576.0,
    ];

    /// The arch's full DSA timing domain, which is also the padded logits row
    /// width the production config carries.
    const FULL_MAX_MODEL_LEN: u32 = 1_048_576;

    fn config(next_n: u32) -> DsaPersistentTopkDecodeKernelConfig {
        DsaPersistentTopkDecodeKernelConfig {
            backends: vec![TORCH_BACKEND, VLLM_BACKEND],
            gpu_name: "NVIDIA H200".to_string(),
            next_n,
            max_model_len: Dim::param("max_model_len", FULL_MAX_MODEL_LEN),
            top_k: 2048,
            logits_row_stride: Dim::param("logits_row_stride", FULL_MAX_MODEL_LEN),
            logits_dtype: DType::Fp32,
            index_dtype: "int32".to_string(),
            context_mode: "uniform".to_string(),
        }
    }

    #[test]
    fn config_and_kind_identity_match_both_production_dispatches() {
        for next_n in [1, 2] {
            let cfg = config(next_n);

            assert_eq!(
                DsaPersistentTopkDecodeSpec::KIND,
                "dsa_persistent_topk_decode"
            );
            assert_eq!(
                DsaPersistentTopkDecodeSpec::profile_kind(),
                "dsa_persistent_topk_decode"
            );
            assert_eq!(cfg.backends(), &[TORCH_BACKEND, VLLM_BACKEND]);
            assert_eq!(cfg.gpu_name(), "NVIDIA H200");
            assert_eq!(cfg.next_n, next_n);
            assert_eq!(cfg.max_model_len, FULL_MAX_MODEL_LEN);
            assert_eq!(cfg.top_k, 2048);
            assert_eq!(cfg.logits_row_stride, FULL_MAX_MODEL_LEN);
            assert_eq!(cfg.logits_dtype, DType::Fp32);
            assert_eq!(cfg.index_dtype, "int32");
            assert_eq!(cfg.context_mode, "uniform");
        }
    }

    #[test]
    fn describe_config_preserves_rich_deployment_dimensions() {
        assert_eq!(
            config(2).describe_config(),
            serde_json::json!({
                "backends": [TORCH_BACKEND, VLLM_BACKEND],
                "gpu_name": "NVIDIA H200",
                "next_n": 2,
                "max_model_len": {
                    "value": 1048576,
                    "expression": "max_model_len",
                    "bindings": {"max_model_len": 1048576},
                },
                "top_k": 2048,
                "logits_row_stride": {
                    "value": 1048576,
                    "expression": "logits_row_stride",
                    "bindings": {"logits_row_stride": 1048576},
                },
                "logits_dtype": "fp32",
                "index_dtype": "int32",
                "context_mode": "uniform",
            })
        );
    }

    #[test]
    fn inputs_are_physical_batch_context_coordinates_and_slot_payloads() {
        for json in [
            r#"{"batch_size":16,"context_len":8192}"#,
            r#"{"batch_size":1,"context_len":0}"#,
        ] {
            let input: DsaPersistentTopkDecodeKernelInput = serde_json::from_str(json).unwrap();
            assert_eq!(
                DsaPersistentTopkDecodeKernelInput::coord_field_names(),
                &["batch_size", "context_len"]
            );

            let expected = serde_json::from_str::<Value>(json).unwrap();
            let expected_coords = [
                expected["batch_size"].as_f64().unwrap(),
                expected["context_len"].as_f64().unwrap(),
            ];
            assert_eq!(&*input.coords(), &expected_coords);

            let slot: SlotInput = input.into();
            assert_eq!(serde_json::to_value(slot).unwrap(), expected);
        }
    }

    #[test]
    fn sweep_grid_has_every_measured_batch_cliff_wave_and_context_boundary() {
        let grid = DsaPersistentTopkDecodeSpec::sweep_grid(&config(1));
        let axes = grid.axes();

        assert_eq!(axes.len(), 2);
        assert_eq!(axes[0], BATCH_AXIS);
        assert_eq!(axes[1], CONTEXT_AXIS);
        assert_eq!(axes[0].len(), 34);
        assert_eq!(axes[1].len(), 22);
        assert!(axes[0].windows(2).all(|pair| pair[0] < pair[1]));
        assert!(axes[1].windows(2).all(|pair| pair[0] < pair[1]));
        assert_eq!(&axes[0][3..6], &[8.0, 12.0, 15.0]);
        assert_eq!(&axes[0][5..8], &[15.0, 16.0, 17.0]);
        assert_eq!(&axes[0][7..11], &[17.0, 23.0, 24.0, 31.0]);
        assert_eq!(&axes[0][10..13], &[31.0, 32.0, 33.0]);
        assert_eq!(&axes[0][12..15], &[33.0, 39.0, 46.0]);
        assert_eq!(&axes[0][13..17], &[39.0, 46.0, 48.0, 64.0]);
        assert_eq!(&axes[0][17..20], &[65.0, 66.0, 67.0]);
        assert_eq!(&axes[0][19..23], &[67.0, 92.0, 96.0, 127.0]);
        assert_eq!(&axes[0][22..25], &[127.0, 128.0, 129.0]);
        assert_eq!(&axes[0][24..27], &[129.0, 130.0, 131.0]);
        assert_eq!(&axes[0][26..29], &[131.0, 132.0, 133.0]);
        assert_eq!(&axes[0][29..32], &[197.0, 198.0, 199.0]);
        assert_eq!(axes[0].first(), Some(&1.0));
        assert_eq!(axes[0].last(), Some(&256.0));
        assert_eq!(axes[1].first(), Some(&0.0));
        assert_eq!(axes[1].last(), Some(&1_048_576.0));
        assert_eq!(axes[0].len() * axes[1].len(), 748);
    }

    #[test]
    fn infeasible_mask_respects_native_speculation_minimum_and_maximum() {
        let next_one = config(1);
        let grid = DsaPersistentTopkDecodeSpec::sweep_grid(&next_one);
        let next_one_mask = DsaPersistentTopkDecodeSpec::infeasible_mask(&next_one, &grid);
        assert_eq!(next_one_mask.len(), 748);
        assert_eq!(next_one_mask.iter().filter(|&&masked| masked).count(), 0);
        let next_one_feasible = next_one_mask.iter().filter(|&&masked| !masked).count();
        assert_eq!(next_one_feasible, 748);

        let next_two = config(2);
        let next_two_mask = DsaPersistentTopkDecodeSpec::infeasible_mask(&next_two, &grid);
        assert_eq!(next_two_mask.len(), 748);
        assert_eq!(next_two_mask.iter().filter(|&&masked| masked).count(), 34);
        let next_two_feasible = next_two_mask.iter().filter(|&&masked| !masked).count();
        assert_eq!(next_two_feasible, 714);
        assert_eq!(next_one_feasible + next_two_feasible, 1462);

        let context_count = grid.axes()[1].len();
        let masked = |batch_size: f64, context_len: f64| {
            let i = grid.axes()[0]
                .iter()
                .position(|&value| value == batch_size)
                .unwrap();
            let j = grid.axes()[1]
                .iter()
                .position(|&value| value == context_len)
                .unwrap();
            next_two_mask[i * context_count + j]
        };
        for batch_size in BATCH_AXIS {
            assert!(masked(*batch_size, 0.0));
            assert!(!masked(*batch_size, 128.0));
            assert!(!masked(*batch_size, 131072.0));
            // The padded logits block is `batch x logits_row_stride`, so even a
            // 1M stride at the largest batch on this axis stays under the
            // allocation budget: nothing here is dropped for size.
            assert!(!masked(*batch_size, 1_048_576.0));
        }
        for batch_size in [12.0, 23.0, 24.0, 39.0, 46.0, 48.0, 92.0, 96.0, 130.0] {
            assert!(masked(batch_size, 0.0));
            assert!(!masked(batch_size, 128.0));
            assert!(!masked(batch_size, 131072.0));
        }
    }

    /// A wider verify group is a config identity, not a new axis: it lifts the
    /// context floor to the group's first row and scales the padded logits
    /// allocation, and nothing else. A defect in either guard would mask the
    /// whole grid or hand the profiler an allocation no card can serve.
    #[test]
    fn wider_verify_groups_only_move_the_context_floor_and_allocation() {
        let cfg = config(6);
        let grid = DsaPersistentTopkDecodeSpec::sweep_grid(&cfg);
        assert_eq!(grid.axes()[0].len() * grid.axes()[1].len(), 748);

        let mask = DsaPersistentTopkDecodeSpec::infeasible_mask(&cfg, &grid);
        // Context 0 sits below the group's first row; nothing else goes.
        assert_eq!(mask.iter().filter(|&&masked| masked).count(), 34);
        assert_eq!(mask.iter().filter(|&&masked| !masked).count(), 714);
        for (index, &context_len) in CONTEXT_AXIS.iter().enumerate() {
            assert_eq!(mask[index], context_len < 5.0, "context {context_len}");
        }
        // A 1M stride of fp32 over six rows is 24 MiB per sequence, so even the
        // largest batch and context on this axis stay inside the budget.
        assert!(!mask[mask.len() - 1]);

        let payloads = DsaPersistentTopkDecodeSpec::enumerate(&cfg, &grid, VLLM_BACKEND);
        assert_eq!(payloads.len(), 748);
        assert_payload(&payloads[0], 1, 0, 6);
        assert_payload(payload_for(&payloads, &grid, 16, 8192), 16, 8192, 6);
        assert_payload(payloads.last().unwrap(), 256, 1_048_576, 6);
    }

    #[test]
    fn both_backends_use_physical_bilinear_cache() {
        assert_eq!(
            DsaPersistentTopkDecodeSpec::cache_kind(TORCH_BACKEND),
            CacheKind::Cache2DLinear(Extrapolation::Product)
        );
        assert_eq!(
            DsaPersistentTopkDecodeSpec::cache_kind(VLLM_BACKEND),
            CacheKind::Cache2DLinear(Extrapolation::Product)
        );
    }

    #[test]
    fn enumerate_matches_the_full_python_wire_schema_before_masking() {
        for next_n in [1, 2] {
            let cfg = config(next_n);
            let grid = DsaPersistentTopkDecodeSpec::sweep_grid(&cfg);
            let payloads = DsaPersistentTopkDecodeSpec::enumerate(&cfg, &grid, VLLM_BACKEND);

            assert_eq!(payloads.len(), 748);
            let expected_names = [
                "backend",
                "batch_size",
                "context_len",
                "context_mode",
                "index_dtype",
                "logits_dtype",
                "logits_row_stride",
                "max_model_len",
                "next_n",
                "top_k",
            ];
            for payload in &payloads {
                let names: Vec<&str> = payload.fields().keys().map(String::as_str).collect();
                assert_eq!(names, expected_names);
                assert_eq!(payload.fields().len(), 10);
            }

            assert_payload(&payloads[0], 1, 0, next_n);
            assert_payload(payload_for(&payloads, &grid, 16, 8192), 16, 8192, next_n);
            let (legacy_lower_batch, legacy_upper_batch) =
                if next_n == 1 { (32, 33) } else { (16, 17) };
            assert_payload(
                payload_for(&payloads, &grid, legacy_lower_batch, 2048),
                legacy_lower_batch,
                2048,
                next_n,
            );
            assert_payload(
                payload_for(&payloads, &grid, legacy_upper_batch, 2049),
                legacy_upper_batch,
                2049,
                next_n,
            );
            for batch_size in [12, 23, 24, 39, 46, 48, 92, 96, 130] {
                assert_payload(
                    payload_for(&payloads, &grid, batch_size, 2047),
                    batch_size,
                    2047,
                    next_n,
                );
            }
            for (batch_size, context_len) in [
                (23, 3800),
                (24, 131072),
                (32, 2500),
                (39, 4800),
                (39, 65536),
                (64, 2049),
                (66, 128),
                (128, 2049),
                (256, 2049),
            ] {
                assert_payload(
                    payload_for(&payloads, &grid, batch_size, context_len),
                    batch_size,
                    context_len,
                    next_n,
                );
            }
            assert_payload(
                payload_for(&payloads, &grid, 132, 32768),
                132,
                32768,
                next_n,
            );
            assert_payload(payload_for(&payloads, &grid, 199, 8192), 199, 8192, next_n);
            assert_payload(payloads.last().unwrap(), 256, 1_048_576, next_n);
        }
    }

    fn payload_for<'a>(
        payloads: &'a [crate::bridge::ArgsPayload],
        grid: &crate::sweep::SweepGrid,
        batch_size: u32,
        context_len: u32,
    ) -> &'a crate::bridge::ArgsPayload {
        let batch_index = grid.axes()[0]
            .iter()
            .position(|&value| value == f64::from(batch_size))
            .unwrap();
        let context_index = grid.axes()[1]
            .iter()
            .position(|&value| value == f64::from(context_len))
            .unwrap();
        &payloads[batch_index * grid.axes()[1].len() + context_index]
    }

    fn assert_payload(
        payload: &crate::bridge::ArgsPayload,
        batch_size: u32,
        context_len: u32,
        next_n: u32,
    ) {
        let fields = payload.fields();
        assert_eq!(fields.get("backend"), Some(&Value::from(VLLM_BACKEND)));
        assert_eq!(fields.get("batch_size"), Some(&Value::from(batch_size)));
        assert_eq!(fields.get("context_len"), Some(&Value::from(context_len)));
        assert_eq!(fields.get("next_n"), Some(&Value::from(next_n)));
        assert_eq!(
            fields.get("max_model_len"),
            Some(&Value::from(FULL_MAX_MODEL_LEN))
        );
        assert_eq!(fields.get("top_k"), Some(&Value::from(2048_u32)));
        assert_eq!(
            fields.get("logits_row_stride"),
            Some(&Value::from(FULL_MAX_MODEL_LEN))
        );
        assert_eq!(fields.get("logits_dtype"), Some(&Value::from("fp32")));
        assert_eq!(fields.get("index_dtype"), Some(&Value::from("int32")));
        assert_eq!(fields.get("context_mode"), Some(&Value::from("uniform")));
        assert_eq!(payload.backend(), Some(VLLM_BACKEND));
    }

    /// Every selection width has its own step on the axis, and all share the rest.
    #[test]
    fn the_context_points_follow_the_selection_width() {
        for top_k in [512, 1000, 2048] {
            let cfg = DsaPersistentTopkDecodeKernelConfig { top_k, ..config(1) };
            let grid = DsaPersistentTopkDecodeSpec::sweep_grid(&cfg);
            let points = &grid.axes()[1];
            assert!(points.windows(2).all(|pair| pair[0] < pair[1]), "{points:?}");
            for step in [top_k, 8192, 32768] {
                let around = [-1.0, 0.0, 1.0].map(|d| f64::from(step) + d);
                assert!(points.windows(3).any(|w| w == around), "{step}: {points:?}");
            }
            assert!(DsaPersistentTopkDecodeSpec::validate_config(&cfg).is_ok());
        }
    }

    /// `cooperative_topk` refuses a call of more than 64 rows, so a config that
    /// names it must not ask the profiler for one; the other backends keep the
    /// whole batch axis.
    #[test]
    fn cooperative_backend_does_not_run_calls_above_its_row_ceiling() {
        for next_n in [1, 4] {
            let mut cfg = config(next_n);
            cfg.top_k = 512;
            cfg.max_model_len = Dim::param("max_model_len", 8192);
            cfg.logits_row_stride = Dim::param("max_model_len", 8192);
            let grid = DsaPersistentTopkDecodeSpec::sweep_grid(&cfg);
            let contexts = grid.axes()[1].len();
            let context = grid.axes()[1]
                .iter()
                .position(|&context_len| context_len == 8192.0)
                .unwrap();
            let unmasked_batches = |cfg: &DsaPersistentTopkDecodeKernelConfig| -> Vec<f64> {
                let mask = DsaPersistentTopkDecodeSpec::infeasible_mask(cfg, &grid);
                let backend = cfg.backends[0];
                let specs = DsaPersistentTopkDecodeSpec::enumerate(cfg, &grid, backend);
                let runs = |cell: usize| !mask[cell] && DsaPersistentTopkDecodeSpec::backend_runs(cfg, backend, &specs[cell]);
                grid.axes()[0]
                    .iter()
                    .enumerate()
                    .filter(|(batch, _)| runs(batch * contexts + context))
                    .map(|(_, &batch_size)| batch_size)
                    .collect()
            };

            assert_eq!(unmasked_batches(&cfg), grid.axes()[0]);
            cfg.backends = vec![COOPERATIVE_BACKEND];
            let kept = unmasked_batches(&cfg);
            assert!(!kept.is_empty());
            assert!(kept
                .iter()
                .all(|batch_size| batch_size * f64::from(next_n) <= 64.0));
            assert_eq!(
                kept.len(),
                grid.axes()[0]
                    .iter()
                    .filter(|&&batch_size| batch_size * f64::from(next_n) <= 64.0)
                    .count()
            );
        }
    }

    #[test]
    fn max_ragged_workload_keeps_its_own_measured_grid() {
        let mut cfg = config(1);
        cfg.top_k = 512;
        cfg.context_mode = "max_ragged".to_string();
        let grid = DsaPersistentTopkDecodeSpec::sweep_grid(&cfg);
        let axes = grid.axes();

        assert_eq!(
            axes[0],
            &[1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0]
        );
        // The top-512 and radix cliffs are bracketed on both sides.
        assert!(axes[1].windows(3).any(|w| w == [511.0, 512.0, 513.0]));
        assert!(axes[1].windows(3).any(|w| w == [32767.0, 32768.0, 32769.0]));
        assert_ne!(
            axes[1],
            DsaPersistentTopkDecodeSpec::sweep_grid(&config(1)).axes()[1]
        );
    }

    #[test]
    fn dtype_tags_expose_fp32_compute_and_no_kv_dtype() {
        let cfg = config(1);

        assert_eq!(cfg.compute_dtype(), Some(DType::Fp32));
        assert_eq!(cfg.kv_dtype(), None);
    }
}
