//! Per-rank IA and indexer launches in a full-depth MSA v2 decode replay.
//! A TP7 batch segment is one compiled dispatch. Interpolation stays within it.

use crate::bridge::{de_backends, ArgsPayload, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{Basis, KernelSpec, PastGrid, register_kernel};
use crate::sweep::{Axis, Coords, SweepCoords, SweepGrid};
use crate::KernelConfig;

// MSA idx_b2_4/indexer_batch_policy.h::topk_split.
const QUARTER_MIN_BLOCKS: u32 = 4096;
const QUARTER_MAX_BLOCKS: u32 = 8192;

/// Paged single-request variant followed by the five ranges in the source segment ABI.
pub const TP7_BATCH_SEGMENTS: [(u32, u32); 6] =
    [(1, 1), (2, 4), (5, 8), (9, 16), (17, 32), (33, 64)];

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct OfficialTargetAttentionKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub stack: String,
    pub operation: String,
    pub rank: u32,
    pub min_batch_size: u32,
    pub max_batch_size: u32,
    pub max_context_len: u32,
    /// Optional deployment bound within the checkpoint position limit.
    #[serde(default)]
    pub deployment_max_context_len: Option<u32>,
    pub verify_width: u32,
    pub block_size: u32,
    pub top_k_blocks: u32,
    pub page_tokens: u32,
    /// Number of pages in the common TP7 target pool. DCP uses contiguous allocation.
    pub pool_pages: Option<u64>,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct OfficialTargetAttentionKernelInput {
    /// Resident tokens before this verify, in request order.
    pub histories: Vec<u32>,
}

impl SweepCoords for OfficialTargetAttentionKernelInput {
    fn coords(&self) -> Coords {
        let b = self.histories.len() as f64;
        let sum: u64 = self.histories.iter().map(|&h| u64::from(h)).sum();
        Coords::new([b, sum as f64 / b])
    }

    fn coord_field_names() -> &'static [&'static str] {
        &["batch_size", "mean_history"]
    }
}

impl OfficialTargetAttentionKernelConfig {
    /// The separate SCORE and TOPK task tables of idx_b2_4, rank-zero compute+receive.
    fn uses_scored_request_axis(&self) -> bool {
        self.stack == "tp7_batch"
            && self.min_batch_size == 2
            && self.operation == "index_compute_receive"
    }

    /// MSA request_scored(past): the final verify row sees more than top-K blocks.
    fn scored(&self, history: u32) -> bool {
        u64::from(history) + u64::from(self.verify_width) - 1
            >= u64::from(self.block_size) * u64::from(self.top_k_blocks)
    }

    /// The continuous axis for the ordinary per-B sweep. Config validation fixes
    /// its small-prefix knots below the first sparse threshold.
    fn ordinary_histories(&self) -> impl Iterator<Item = u32> {
        let last = self.max_context_len - self.verify_width;
        let sparse = self.block_size * self.top_k_blocks;
        // The DCP attention+lookahead launch has its own measured intermediate
        // contexts between the fourth and sixteenth sparse windows.
        let lookahead = self.stack == "dcp8" && self.operation == "attention_with_next_index";
        let midpoints = lookahead.then_some([6 * sparse, 8 * sparse, 12 * sparse]);
        [1, self.block_size, self.page_tokens, sparse, 4 * sparse]
            .into_iter()
            .chain(midpoints.into_iter().flatten())
            .chain(std::iter::successors(Some(16 * sparse), |h| {
                h.checked_mul(4)
            }))
            .take_while(move |&h| h < last)
            .chain([last])
    }

    /// MSA idx_b2_4/indexer_batch_policy.h::topk_split selects four units for
    /// each verify row with 4096..8192 visible blocks in calls of at most 16 rows.
    fn quarter_anchors(&self) -> [u32; 3] {
        [
            QUARTER_MIN_BLOCKS - 1,
            (QUARTER_MIN_BLOCKS + QUARTER_MAX_BLOCKS) / 2,
            QUARTER_MAX_BLOCKS - 1,
        ]
        .map(|n| n * self.block_size)
    }

    fn quarter_request(&self, history: u32) -> bool {
        let first = history / self.block_size + 1;
        let last = (u64::from(history) + u64::from(self.verify_width) - 1)
            / u64::from(self.block_size)
            + 1;
        first >= QUARTER_MIN_BLOCKS && last <= u64::from(QUARTER_MAX_BLOCKS)
    }

    fn uses_quarter_grid(&self) -> bool {
        if !self.uses_scored_request_axis() {
            return false;
        }
        let first = self.quarter_anchors()[0];
        let deployment = self
            .deployment_max_context_len
            .unwrap_or(self.max_context_len);
        let required = u64::from(first + 1).div_ceil(u64::from(self.page_tokens)) + 1;
        self.max_context_len >= first + self.verify_width
            && deployment >= first + self.verify_width
            && self.pool_pages.is_some_and(|pool| pool >= required)
    }

    fn anchors_for_deployment(&self, anchors: impl Iterator<Item = u32>) -> Vec<u32> {
        let upper = self
            .deployment_max_context_len
            .unwrap_or(self.max_context_len)
            .saturating_sub(self.verify_width)
            .max(1);
        let mut out = Vec::new();
        for h in anchors {
            if h > self.max_context_len - self.verify_width {
                break;
            }
            out.push(h);
            if h >= upper {
                break;
            }
        }
        out
    }

    fn history_cell(&self, coords: &[f64]) -> (Vec<u32>, bool) {
        let b = coords[0] as usize;
        let source = coords.get(2).copied().unwrap_or(0.) as u32;
        let (h, supported) = if self.uses_quarter_grid() {
            // Each source dispatch has its own measured history knots. The
            // common integer axis identifies a knot in that dispatch, retaining
            // one physical DB key per input without sampling unrelated planes.
            let i = coords[1] as usize;
            let anchors = if source >= 2 {
                self.anchors_for_deployment(self.quarter_anchors().into_iter())
            } else {
                self.anchors_for_deployment(self.ordinary_histories())
            };
            (
                anchors.get(i).copied().unwrap_or(1),
                i < anchors.len() && (source < 2 || b == 2),
            )
        } else {
            (coords[1] as u32, true)
        };
        let mut histories = vec![h; b];
        if source == 1 || source == 2 {
            histories[1..].fill(self.page_tokens);
        }
        if source == 2 && b == 2 {
            // A small physical pool can fit the long request plus one partial
            // page but cannot always fit a full-page prefix and its verify rows.
            // Request the actual shorter geometry for that deployment's fill.
            let pages = |h: u32| {
                (u64::from(h) + u64::from(self.verify_width)).div_ceil(u64::from(self.page_tokens))
            };
            if self
                .pool_pages
                .is_some_and(|p| pages(h) + pages(self.page_tokens) > p)
            {
                histories[1] = 1;
            }
        }
        (histories, supported && (source != 1 || self.scored(h)))
    }
}

/// Fractional knot number that preserves linear interpolation in physical token
/// length. Different source paths can have different knots on the same grid.
fn fractional_knot(history: f64, mut anchors: impl Iterator<Item = u32>) -> f64 {
    let mut previous = f64::from(anchors.next().expect("history knots"));
    let mut last_index = 0.;
    let mut spacing = 1.;
    for value in anchors {
        let next = f64::from(value);
        spacing = next - previous;
        if history <= next {
            return last_index + (history - previous) / spacing;
        }
        last_index += 1.;
        previous = next;
    }
    last_index + (history - previous) / spacing
}

pub struct OfficialTargetAttentionSpec;

impl KernelSpec for OfficialTargetAttentionSpec {
    type Config = OfficialTargetAttentionKernelConfig;
    type Input = OfficialTargetAttentionKernelInput;
    const KIND: KernelKind = "official_target_attention";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Rough);

    fn validate_config(c: &Self::Config) -> anyhow::Result<()> {
        let segment = (c.min_batch_size, c.max_batch_size);
        let valid = match c.stack.as_str() {
            "dcp8" => {
                segment == (1, 1)
                    && c.pool_pages.is_none()
                    && matches!(
                        c.operation.as_str(),
                        "index_only_first"
                            | "index_only"
                            | "attention_only"
                            | "attention_with_next_index"
                    )
            }
            "tp7_batch" => {
                TP7_BATCH_SEGMENTS
                    .iter()
                    .any(|&(lo, hi)| segment.0 == lo && (lo..=hi).contains(&segment.1))
                    && c.pool_pages
                        .is_some_and(|p| p >= u64::from(c.min_batch_size))
                    && if c.rank == 0 {
                        matches!(
                            c.operation.as_str(),
                            "index_compute" | "index_compute_receive" | "index_receive"
                        )
                    } else {
                        c.operation == "attention"
                    }
            }
            _ => false,
        };
        anyhow::ensure!(
            valid && c.rank < 8,
            "invalid official target rank, operation, pool or dispatch segment"
        );
        // Source instantiations at MSA nv_dev 8d4b5a10. A different checkpoint
        // geometry needs its own official instantiation and numerical qualification.
        anyhow::ensure!(
            c.verify_width == 8
                && c.block_size == 16
                && c.top_k_blocks == 128
                && c.page_tokens == 512
                && c.deployment_max_context_len
                    .is_none_or(|limit| (1..=c.max_context_len).contains(&limit))
                && (c.verify_width + 1..=1_048_576).contains(&c.max_context_len),
            "unsupported MSA SM103 verify, sparse-block, page or position geometry"
        );
        Ok(())
    }

    fn sweep_grid(c: &Self::Config) -> SweepGrid {
        let histories = c.anchors_for_deployment(c.ordinary_histories());
        let mut batches = vec![c.min_batch_size, c.max_batch_size];
        batches.dedup();
        let mut axes = vec![Axis::values(batches)];
        if c.uses_quarter_grid() {
            axes.push(Axis::values(0..histories.len() as u32));
            // Ordinary, one SCORE, one quarter request, two quarter requests.
            axes.push(Axis::values([0, 1, 2, 3]));
        } else {
            axes.push(Axis::values(histories));
            if c.uses_scored_request_axis() {
                axes.push(Axis::values([0, 1]));
            }
        }
        SweepGrid::new(axes)
    }

    fn cache_kind(_: &'static str) -> CacheKind {
        CacheKind::Cache2DLinear(Extrapolation::Sum)
    }

    fn cache_kind_for_config(c: &Self::Config, backend: &'static str) -> CacheKind {
        if c.uses_scored_request_axis() {
            CacheKind::Cache3DLinear(Extrapolation::Sum)
        } else {
            Self::cache_kind(backend)
        }
    }

    fn cache_coord_field_names(c: &Self::Config) -> &'static [&'static str] {
        if c.uses_quarter_grid() {
            &["batch_size", "history_knot_index", "topk_dispatch"]
        } else if c.uses_scored_request_axis() {
            &["batch_size", "history", "single_scored_request"]
        } else {
            OfficialTargetAttentionKernelInput::coord_field_names()
        }
    }

    fn cache_coords(c: &Self::Config, input: &Self::Input) -> Coords {
        let ordinary = input.coords();
        if !c.uses_scored_request_axis() {
            return ordinary;
        }
        let quarter_grid = c.uses_quarter_grid();
        // The two measured planes have either eight quarter rows and eight
        // trivial rows or sixteen quarter rows. Mixed compact/quarter rows
        // carry a different task table and retain their ordinary projection.
        if quarter_grid
            && input.histories.len() == 2
            && input
                .histories
                .iter()
                .all(|&h| c.quarter_request(h) || !c.scored(h))
        {
            let mut count = 0;
            let mut total = 0_u64;
            for &h in &input.histories {
                if c.quarter_request(h) {
                    count += 1;
                    total += u64::from(h);
                }
            }
            if count > 0 {
                let query = total as f64 / f64::from(count);
                return Coords::new([
                    2.,
                    fractional_knot(query, c.quarter_anchors().into_iter()),
                    f64::from(1 + count),
                ]);
            }
        }
        let mut scored = input.histories.iter().copied().filter(|&h| c.scored(h));
        let (history, source) = match (scored.next(), scored.next()) {
            (Some(h), None) => (f64::from(h), 1.),
            _ => (ordinary[1], 0.),
        };
        let y = if quarter_grid {
            fractional_knot(history, c.ordinary_histories())
        } else {
            history
        };
        Coords::new([ordinary[0], y, source])
    }

    fn infeasible_mask(c: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        let Some(pool) = c.pool_pages else {
            return Vec::new();
        };
        grid.expand(|coords| {
            let (histories, supported) = c.history_cell(coords);
            if !supported {
                return true;
            }
            let pages: u64 = histories
                .into_iter()
                .map(|h| {
                    (u64::from(h) + u64::from(c.verify_width)).div_ceil(u64::from(c.page_tokens))
                })
                .sum();
            pages > pool
        })
    }

    fn enumerate(c: &Self::Config, grid: &SweepGrid, backend: &'static str) -> Vec<ArgsPayload> {
        grid.expand(|coords| {
            ArgsPayload::new()
                .with("backend", backend)
                .with("stack", c.stack.clone())
                .with("operation", c.operation.clone())
                .with("rank", c.rank)
                .with("histories", c.history_cell(coords).0)
        })
    }
}

register_kernel!(OfficialTargetAttentionKernel, OfficialTargetAttentionSpec);

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> OfficialTargetAttentionKernelConfig {
        OfficialTargetAttentionKernelConfig {
            backends: vec!["minimax_msa_v2_sm103"],
            gpu_name: "B300".into(),
            stack: "tp7_batch".into(),
            operation: "index_compute_receive".into(),
            rank: 0,
            min_batch_size: 2,
            max_batch_size: 4,
            max_context_len: 1_048_576,
            deployment_max_context_len: None,
            verify_width: 8,
            block_size: 16,
            top_k_blocks: 128,
            page_tokens: 512,
            pool_pages: Some(12),
        }
    }

    #[test]
    fn only_dcp_attention_with_lookahead_reads_midpoint_profiles() {
        let mut c = config();
        let baseline: Vec<_> = c.ordinary_histories().collect();
        c.stack = "dcp8".into();
        for role in ["index_only_first", "index_only", "attention_only"] {
            c.operation = role.into();
            assert_eq!(c.ordinary_histories().collect::<Vec<_>>(), baseline);
        }
        c.operation = "attention_with_next_index".into();
        c.deployment_max_context_len = Some(20_000);
        assert_eq!(
            c.anchors_for_deployment(c.ordinary_histories()),
            [1, 16, 512, 2048, 8192, 12288, 16384, 24576]
        );
        c.max_context_len = 14336 + c.verify_width;
        assert_eq!(c.ordinary_histories().last(), Some(14336));
    }

    #[test]
    fn deployment_keeps_checkpoint_interpolation_endpoints() {
        let mut c = config();
        c.deployment_max_context_len = Some(65_536);
        assert_eq!(
            OfficialTargetAttentionSpec::sweep_grid(&c).axes()[1],
            [1., 16., 512., 2048., 8192., 32768., 131072.]
        );
        c.deployment_max_context_len = Some(c.verify_width + 512);
        assert_eq!(
            OfficialTargetAttentionSpec::sweep_grid(&c).axes()[1],
            [1., 16., 512.]
        );
    }

    #[test]
    fn rank_dispatch_and_physical_keys() {
        let mut c = config();
        assert!(OfficialTargetAttentionSpec::validate_config(&c).is_ok());
        let grid = OfficialTargetAttentionSpec::sweep_grid(&c);
        assert_eq!(grid.axes()[0], [2., 4.]);
        assert_eq!(
            grid.axes()[1],
            [1., 16., 512., 2048., 8192., 32768., 131072., 524288., 1048568.]
        );
        let specs = OfficialTargetAttentionSpec::enumerate(&c, &grid, "minimax_msa_v2_sm103");
        let mask = OfficialTargetAttentionSpec::infeasible_mask(&c, &grid);
        for (i, (s, cap)) in specs.iter().zip(mask).enumerate() {
            let fields = s.fields();
            let hs = fields["histories"].as_array().unwrap();
            let pages: u64 = hs
                .iter()
                .map(|h| (h.as_u64().unwrap() + 8).div_ceil(512))
                .sum();
            let impossible_single = i % 2 == 1 && !c.scored(hs[0].as_u64().unwrap() as u32);
            assert_eq!(cap, impossible_single || pages > 12);
            assert_eq!(fields["rank"], 0);
            assert_eq!(fields["operation"], "index_compute_receive");
        }
        c.rank = 1;
        assert!(OfficialTargetAttentionSpec::validate_config(&c).is_err());
        c.operation = "attention".into();
        assert!(OfficialTargetAttentionSpec::validate_config(&c).is_ok());
        c.min_batch_size = 1;
        assert!(OfficialTargetAttentionSpec::validate_config(&c).is_err());
        c.max_batch_size = 1;
        assert!(OfficialTargetAttentionSpec::validate_config(&c).is_ok());
    }

    #[test]
    fn score_axis_follows_the_last_verify_row_for_the_small_index_dispatch() {
        let mut c = config();
        let coords = |c: &_, hs: &[u32]| {
            OfficialTargetAttentionSpec::cache_coords(
                c,
                &OfficialTargetAttentionKernelInput {
                    histories: hs.to_vec(),
                },
            )
            .to_vec()
        };
        assert_eq!(coords(&c, &[512, 2040, 512]), [3., 1021.3333333333334, 0.]);
        assert_eq!(coords(&c, &[512, 2041, 512]), [3., 2041., 1.]);
        assert_eq!(coords(&c, &[2048, 8192]), [2., 5120., 0.]);
        c.operation = "index_receive".into();
        assert_eq!(coords(&c, &[512, 2048]), [2., 1280.]);
    }

    #[test]
    fn a_single_long_scored_history_reserves_pages_for_each_short_prefix() {
        let mut c = config();
        c.deployment_max_context_len = Some(32_776);
        for (pages, expected_drop) in [(70, true), (71, false)] {
            c.pool_pages = Some(pages);
            let grid = OfficialTargetAttentionSpec::sweep_grid(&c);
            let coords = grid.expand(|v| v.to_vec());
            let mask = OfficialTargetAttentionSpec::infeasible_mask(&c, &grid);
            let idx = coords.iter().position(|p| p == &[4., 32768., 1.]).unwrap();
            let uniform = coords.iter().position(|p| p == &[4., 32768., 0.]).unwrap();
            assert_eq!(mask[idx], expected_drop);
            assert!(mask[uniform]);
        }
    }

    #[test]
    fn source_quarter_window_keeps_separate_physical_anchors() {
        let mut c = config();
        c.pool_pages = Some(3150);
        let coords = |hs: &[u32]| {
            OfficialTargetAttentionSpec::cache_coords(
                &c,
                &OfficialTargetAttentionKernelInput {
                    histories: hs.to_vec(),
                },
            )
            .to_vec()
        };
        assert_eq!(coords(&[65520, 512]), [2., 0., 2.]);
        assert_eq!(coords(&[98304, 98304]), [2., 1., 3.]);
        assert_eq!(coords(&[131056, 512]), [2., 2., 2.]);
        assert_eq!(coords(&[65536, 2040])[2], 2.);
        assert_eq!(coords(&[65536, 2041])[2], 0.);
        assert_eq!(coords(&[131056, 16384])[2], 0.);
        assert_eq!(coords(&[512, 65513])[2], 1.);
        assert_eq!(coords(&[512, 131071])[2], 1.);
        assert_eq!(coords(&[512, 65512])[2], 1.);
        assert_eq!(coords(&[512, 131072])[2], 1.);
        assert_eq!(coords(&[512, 512, 65536])[2], 1.);
        assert_eq!(coords(&[512, 512, 8192]), [3., 4., 1.]);
        let mid = (8192 + 32768) / 2;
        assert_eq!(coords(&[mid, mid, mid]), [3., 4.5, 0.]);

        let grid = OfficialTargetAttentionSpec::sweep_grid(&c);
        let mask = OfficialTargetAttentionSpec::infeasible_mask(&c, &grid);
        let cells = grid.expand(|point| (point[2], c.history_cell(point).0));
        let quarter_keys: Vec<_> = cells
            .into_iter()
            .zip(mask)
            .filter_map(|((source, hs), drop)| (source >= 2. && !drop).then_some(hs))
            .collect();
        assert_eq!(
            quarter_keys,
            [
                vec![65520, 512],
                vec![65520, 65520],
                vec![98304, 512],
                vec![98304, 98304],
                vec![131056, 512],
                vec![131056, 131056]
            ]
        );
    }

    #[test]
    fn quarter_at_minimum_pool_requests_the_real_one_page_peer() {
        let mut c = config();
        c.pool_pages = Some(128);
        assert!(!c.uses_quarter_grid());
        c.pool_pages = Some(129);
        assert!(c.uses_quarter_grid());
        assert_eq!(c.history_cell(&[2., 0., 2.]), (vec![65520, 1], true));
        let grid = OfficialTargetAttentionSpec::sweep_grid(&c);
        let cells = grid.expand(|x| x.to_vec());
        let masks = OfficialTargetAttentionSpec::infeasible_mask(&c, &grid);
        assert!(!masks[cells.iter().position(|x| x == &[2., 0., 2.]).unwrap()]);
        assert!(masks[cells.iter().position(|x| x == &[2., 0., 3.]).unwrap()]);
    }

    #[test]
    fn input_retains_actual_prefix_lengths() {
        let raw = serde_json::json!({"histories": [2048, 16, 512, 8192]});
        let input: OfficialTargetAttentionKernelInput =
            serde_json::from_value(raw.clone()).unwrap();
        assert_eq!(serde_json::to_value(&input).unwrap(), raw);
        assert_eq!(&*input.coords(), &[4., 2692.]);
    }
}
