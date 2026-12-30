//! DSA persistent decode top-k kernel.
//!
//! The cache is on `(batch_size, context_len)`: batches whose requests all have
//! one length. The context points follow the config's `top_k`
//! ([`context_points`]).
//!
//! A batch of unequal requests is one launch priced from several of those
//! points. Each row is one block, and the kernel's shared memory (128 KiB in
//! `persistent_topk`) lets an SM hold one block, so blocks go in row order to
//! the first free SM (vLLM `csrc/libtorch_stable/topk.cu`: a grid of
//! `num_rows`; `cooperative_topk.cu` gives a row a cluster of SMs and takes at
//! most 64 rows, always one wave). A uniform launch of the same row count runs
//! `W = ceil(rows / SMs)` such waves, so a row of context `c` holds its SM for
//! `time(batch, c) / W`, and the launch ends with its last SM
//! ([`KernelSpec::price`]). One wave lasts as long as its slowest row, and a
//! uniform batch gets its own measured time back.
//!
//! Against mixed batches measured on B200 (longest request 8192 to 524288, 10%
//! to 75% of the keys a uniform batch would have; scores drawn from one served
//! indexer's), batches past one wave are off by 4 to 5% on average on
//! `vllm_cuda` and `deep_select` and 9% on `vllm_cuda_graph`. The longest
//! context alone is 90 to 123% off, the mean context 13 to 16%.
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
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel, sm_count};
use crate::kernels::sparse_indexer_topk::{runs_rows, validate_next_n};
use crate::sweep::{Axis, Coords, SweepGrid, MAX_PROFILE_ALLOCATION_BYTES};
use crate::{Dim, KernelConfig, LeafMetrics, SweepCoords};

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

/// The requests of one launch: how many keys each one's rows select from.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct DsaPersistentTopkDecodeRequests {
    pub context_lens: Vec<u32>,
}

impl SweepCoords for DsaPersistentTopkDecodeRequests {
    /// The uniform batch at the longest context.
    fn coords(&self) -> Coords {
        let longest = self.context_lens.iter().copied().max().unwrap_or(0);
        Coords::new([self.context_lens.len() as f64, f64::from(longest)])
    }

    fn coord_field_names() -> &'static [&'static str] {
        &["batch_size", "context_len"]
    }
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
    type Input = DsaPersistentTopkDecodeRequests;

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

    fn price(
        config: &Self::Config,
        input: &Self::Input,
        _coords: &Coords,
        point: &mut impl FnMut(&Coords) -> LeafMetrics,
    ) -> LeafMetrics {
        let sms = sm_count(&config.gpu_name).expect("validate_config checks the SM count");
        let batch_size = input.context_lens.len() as f64;
        let waves = f64::from((input.context_lens.len() as u32 * config.next_n).div_ceil(sms));
        let mut total = LeafMetrics::ZERO;
        let mut last: Option<(u32, LeafMetrics)> = None;
        let request_row_ms = input.context_lens.iter().map(|&context_len| {
            let uniform = match last {
                Some((seen, uniform)) if seen == context_len => uniform,
                _ => point(&Coords::new([batch_size, f64::from(context_len)])),
            };
            last = Some((context_len, uniform));
            total.add(uniform);
            f64::from(uniform.m.time_ms) / waves
        });
        let time_ms = list_schedule_ms(request_row_ms, config.next_n, sms);
        // Each request does its share of the uniform batch's work.
        total.m.scale((1.0 / batch_size) as f32);
        total.m.time_ms = time_ms as f32;
        total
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
        validate_next_n(config.next_n)?;
        sm_count(&config.gpu_name)?;
        Ok(())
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

/// When the last of `sms` SMs is free, each request's `next_n` rows going in
/// order to the first free one. `request_row_ms` is one row's time per request.
fn list_schedule_ms(
    mut request_row_ms: impl Iterator<Item = f64>,
    next_n: u32,
    sms: u32,
) -> f64 {
    // Each row goes to an earliest-free slot. Which of two equally free
    // slots takes it cannot change the multiset of free times, so the
    // makespan is the same for any such pick. A winner tree over the slots
    // keeps, in each node, the earliest free time below it and its slot, so
    // the pick is the root and a row replays one leaf-to-root path, each
    // step comparing two adjacent siblings. Free times start at +0.0 and
    // only grow by non-negative costs, so their bits order them as
    // `total_cmp` does.
    let slots = sms as usize;
    let leaves = slots.next_power_of_two();
    // Node `i` has children `2i` and `2i + 1`; leaf `slot` is node `leaves + slot`.
    let mut time = vec![u64::MAX; 2 * leaves];
    let mut slot_of = vec![0u32; 2 * leaves];
    for slot in 0..leaves {
        slot_of[leaves + slot] = slot as u32;
    }
    // The first wave: while a slot is still untouched at +0.0, it is an
    // earliest-free one, so row `i` of the first `slots` rows takes slot `i`
    // (0.0 + cost is the cost) and the tree is built once after it.
    let mut pending = (0u32, 0.0f64);
    let mut filled = 0;
    'wave: while filled < slots {
        let Some(cost) = request_row_ms.next() else { break };
        for row in 0..next_n {
            if filled == slots {
                pending = (next_n - row, cost);
                break 'wave;
            }
            time[leaves + filled] = (0.0f64 + cost).to_bits();
            filled += 1;
        }
    }
    for slot in filled..slots {
        time[leaves + slot] = 0.0f64.to_bits();
    }
    let settle = |time: &mut [u64], slot_of: &mut [u32], node: usize| {
        let left = 2 * node;
        let pick = if time[left + 1] < time[left] {
            left + 1
        } else {
            left
        };
        time[node] = time[pick];
        slot_of[node] = slot_of[pick];
    };
    for node in (1..leaves).rev() {
        settle(&mut time, &mut slot_of, node);
    }
    let (left_over, left_over_cost) = pending;
    let rows = std::iter::once((left_over, left_over_cost))
        .chain(request_row_ms.map(|cost| (next_n, cost)));
    for (count, cost) in rows {
        for _ in 0..count {
            let slot = if leaves == 1 { 0 } else { slot_of[1] as usize };
            let mut node = leaves + slot;
            time[node] = (f64::from_bits(time[node]) + cost).to_bits();
            node /= 2;
            while node >= 1 {
                settle(&mut time, &mut slot_of, node);
                node /= 2;
            }
        }
    }
    time[leaves..leaves + slots]
        .iter()
        .map(|&bits| f64::from_bits(bits))
        .fold(0.0, f64::max)
}

register_kernel!(DsaPersistentTopkDecodeKernel, DsaPersistentTopkDecodeSpec);

#[cfg(test)]
mod tests {
    use super::{
        list_schedule_ms, DsaPersistentTopkDecodeKernelConfig, DsaPersistentTopkDecodeRequests,
        DsaPersistentTopkDecodeSpec,
    };
    use crate::bridge::DType;
    use crate::cache::{CacheKind, Extrapolation};
    use crate::sweep::Coords;
    use crate::kernels::engine::{KernelConfig, KernelSpec};
    use crate::kernels::sparse_indexer_topk::COOPERATIVE_BACKEND;
    use crate::{Dim, LeafMetrics, SlotInput, SweepCoords};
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
            context_mode: "uniform_random".to_string(),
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
            assert_eq!(cfg.context_mode, "uniform_random");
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
                "context_mode": "uniform_random",
            })
        );
    }

    #[test]
    fn an_input_lies_at_its_batch_and_longest_context() {
        let json = serde_json::json!({"context_lens": [8192, 600, 16384]});
        let input: DsaPersistentTopkDecodeRequests = serde_json::from_value(json.clone()).unwrap();
        assert_eq!(DsaPersistentTopkDecodeRequests::coord_field_names(), &["batch_size", "context_len"]);
        assert_eq!(&*input.coords(), &[3.0, 16384.0]);
        let slot: SlotInput = input.into();
        assert_eq!(serde_json::to_value(slot).unwrap(), json);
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
        assert_eq!(fields.get("context_mode"), Some(&Value::from("uniform_random")));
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

    /// Catches a decode top-k that prices a batch past one wave at its longest
    /// row (each slot then holds one row) or at the total work over the slots
    /// (ignoring that one long row bounds the makespan).
    #[test]
    fn list_schedule_gives_each_row_the_first_free_sm() {
        let schedule = |row_ms: &[f64], next_n, sms| list_schedule_ms(row_ms.iter().copied(), next_n, sms);
        // Two slots, two rows per request: each slot takes 10, 1, 1.
        assert_eq!(schedule(&[10.0, 1.0, 1.0], 2, 2), 12.0);
        // One long request on its own slot bounds the makespan.
        assert_eq!(schedule(&[1.0, 1.0, 1.0, 20.0], 1, 2), 21.0);
        assert_eq!(schedule(&[], 4, 148), 0.0);
    }

    /// The winner tree matches a heap of f64 slots bit for bit, ties and one
    /// slot included.
    #[test]
    fn list_schedule_matches_a_heap() {
        use std::collections::BinaryHeap;
        struct Free(f64);
        impl Ord for Free {
            fn cmp(&self, other: &Self) -> std::cmp::Ordering {
                other.0.total_cmp(&self.0)
            }
        }
        impl PartialOrd for Free {
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }
        impl PartialEq for Free {
            fn eq(&self, other: &Self) -> bool {
                self.cmp(other).is_eq()
            }
        }
        impl Eq for Free {}
        let heap_ms = |pools: &[u32], next_n: u32, slots: u32, row_ms: &dyn Fn(u32) -> f64| {
            let mut heap: BinaryHeap<Free> = (0..slots).map(|_| Free(0.0)).collect();
            for &pools in pools {
                let cost = row_ms(pools);
                for _ in 0..next_n {
                    heap.peek_mut().unwrap().0 += cost;
                }
            }
            heap.into_iter().map(|free| free.0).fold(0.0, f64::max)
        };
        let row_ms = |pools: u32| (f64::from(pools) * 0.0137 + 0.001).max(0.0);
        let mut state = 0x2545_f491_4f6c_dd1du64;
        for case in 0..400u32 {
            let slots = [1, 2, 3, 7, 64, 148, 170][case as usize % 7];
            let next_n = 1 + case % 8;
            let len = (case * 37) % 900;
            let pools: Vec<u32> = (0..len)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    // Few distinct values, so slots tie often.
                    (state % 40) as u32 * if case % 3 == 0 { 1 } else { 97 }
                })
                .collect();
            let tree = list_schedule_ms(pools.iter().map(|&pools| row_ms(pools)), next_n, slots);
            let heap = heap_ms(&pools, next_n, slots, &row_ms);
            assert_eq!(tree.to_bits(), heap.to_bits(), "case {case}");
        }
    }

    /// A uniform batch costs its own row whatever the wave count; one long
    /// request among short ones ends one wave late, not after every wave.
    #[test]
    fn a_batch_is_priced_from_each_requests_own_context() {
        let mut cfg = config(4);
        cfg.gpu_name = "NVIDIA B200".into();
        // 148 SMs. Every wave takes 1 ms per 1000 keys; 1 flop per row key.
        let price = |context_lens: Vec<u32>| {
            let waves = (context_lens.len() * 4).div_ceil(148) as f32;
            let mut point = |coords: &Coords| {
                let mut leaf = LeafMetrics::ZERO;
                leaf.m.time_ms = waves * coords[1] as f32 / 1000.0;
                leaf.m.flops = (coords[0] * 4.0 * coords[1]) as f32;
                leaf
            };
            let input = DsaPersistentTopkDecodeRequests { context_lens };
            let leaf = DsaPersistentTopkDecodeSpec::price(&cfg, &input, &input.coords(), &mut point);
            (leaf.m.time_ms, leaf.m.flops)
        };
        assert_eq!(price(vec![2000; 37]), (2.0, 296_000.0));
        assert_eq!(price(vec![2000; 74]), (4.0, 592_000.0));
        // One wave: its longest row.
        assert_eq!(price([vec![1000; 36], vec![9000]].concat()).0, 9.0);
        // Two waves, the long request in the first: the short rows finish on the other SMs.
        assert_eq!(price([vec![9000], vec![1000; 73]].concat()), (9.0, 4.0 * (9000.0 + 73_000.0)));
    }

    #[test]
    fn a_gpu_without_a_recorded_sm_count_is_refused() {
        let mut cfg = config(1);
        assert!(DsaPersistentTopkDecodeSpec::validate_config(&cfg).is_ok());
        cfg.gpu_name = "NVIDIA A100-SXM4-80GB".into();
        let error = DsaPersistentTopkDecodeSpec::validate_config(&cfg).unwrap_err();
        assert!(error.to_string().contains("sm_count"), "{error}");
    }
}
