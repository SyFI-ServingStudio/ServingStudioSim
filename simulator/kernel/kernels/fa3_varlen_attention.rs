//! FlashAttention-3 varlen attention over one paged batch: vLLM's
//! `flash_attn_varlen_func(fa_version=3)` as `FlashAttentionImpl.forward`
//! issues it (vllm/v1/attention/backends/flash_attn.py), one call per layer for
//! the whole scheduler step, decode and prefill requests together.
//!
//! The call issues `FlashAttnFwdSm90` and, when its split count is above 1,
//! `FlashAttnFwdCombine`. The launch that counts tiles and splits
//! (`prepare_varlen_num_blocks`) runs once per step, before the layers, and is
//! not part of the call.
//!
//! The batch projects to `(num_decode_requests, prefill_tokens,
//! equivalent_context)` by the shared varlen projection (`varlen_projection`);
//! this file holds the FA3 rules, read from flash-attention 9cd61de
//! (`hopper/`; cb32b88, vLLM v0.36.0's pin, has the same files):
//!
//! - The split count passed to the call (`num_splits`). A step whose decode and
//!   prefill tokens together are at most `max_cudagraph_capture_size` passes a
//!   fixed cap, vLLM's `flash_attn_max_num_splits_for_cuda_graph`
//!   (`FlashAttentionMetadataBuilder.build` compares `num_actual_tokens`); a
//!   longer one passes 0 and FA3 picks the count from the longest query and
//!   context as if the batch held one request (heuristics.h
//!   `num_splits_heuristic`). A count above 1 selects the kernel with a float32
//!   partial output and the combine, whatever the requests then split into, so
//!   the count is part of the row key. The two kernels do not share a grid cell:
//!   the prefill axis has a point on each side of the longest graph step, whose
//!   tokens follow the decodes beside them ([`VarlenCall::prefill_tokens`]), and
//!   a step is placed between the points of its own side.
//! - Each request's own splits: its KV tiles over 1.1x the tiles every SM gets,
//!   at most the passed count (flash_prepare_scheduler.cu,
//!   [`request_splits`]); one each past 992 requests.
//! - Dispatch: the SMs take tiles from one counter in batch order
//!   (tile_scheduler.hpp `VarlenDynamicPersistentTileScheduler`), so a long
//!   request behind short ones starts late. Batch size, longest and total
//!   context do not carry this: of two batches of 64 requests equal in all
//!   three, one of many lengths runs about a quarter longer than one long
//!   request among equal ones (modelled).

use crate::bridge::{de_backends, ArgsPayload, DType, KernelKind};
use crate::cache::{CacheKind, Extrapolation};
use crate::kernels::engine::{register_kernel, sm_count, Basis, KernelSpec, PastGrid};
use crate::kernels::paged_attn_batch_decode::MAX_KV_BYTES;
use crate::kernels::varlen_projection::{
    canonical_pairs, counts, project, CtaSchedule, VarlenCall, VarlenTiling, CONTEXT_TILE_OFFSET,
};
use crate::sweep::{Axis, Coords, SweepGrid};
use crate::{Dim, KernelConfig, SweepCoords};

/// The fp8 paged kernel's tile: 128 packed query rows by 128 keys (tile_size.h
/// `tile_size_fwd_sm90`, element size 1, head dim over 192).
const TILE_M: u32 = 128;
const TILE_N: f64 = 128.0;
/// `flash_attn_max_num_splits_for_cuda_graph`, vLLM's default.
const GRAPH_SPLITS: u32 = 32;
/// `num_splits_heuristic`'s cap (flash_api.cpp `get_num_splits`).
const MAX_SPLITS: u32 = 128;
/// Requests one CTA of the prepare launch handles; past it nothing splits.
const PREPARE_MAX_REQUESTS: usize = 31 * 32;
/// The margin on the tiles an SM gets.
const PREPARE_MARGIN: f64 = 1.1;
/// Fitted with [`queue_makespan`](super::varlen_projection) to 1,722 decode-only
/// H100 and H200 rows of canonical batches: 0.12 and 0.05 of the critical path's
/// cost per tile. Those rows passed another split count. On batches held out from
/// this kind's own grid it stays within 5% (group medians) on the H200; on the H100
/// decode-only batches of mixed lengths read 7 to 10% high.
const SHARED_WORK_WEIGHT: f64 = 0.1;
/// Decode-request counts besides the edges of [`decode_axis`].
const DECODE_KNOTS: [u32; 7] = [0, 1, 4, 16, 64, 128, 256];
/// The longest prefill step on the grid, or twice the longest graph step; time is
/// linear in the tokens there.
const PREFILL_TOP: u32 = 8192;
/// The most requests the runner batches.
const MAX_REQUESTS: u32 = 1024;
const CONTEXT_AXIS: [u32; 6] = [
    1,
    512 + CONTEXT_TILE_OFFSET,
    2048 + CONTEXT_TILE_OFFSET,
    8192 + CONTEXT_TILE_OFFSET,
    32768 + CONTEXT_TILE_OFFSET,
    131072,
];
/// Past the grid the cache extends its line, so the projection looks this far.
const LONGEST_CONTEXT: u32 = 1 << 20;

#[derive(KernelConfig, Hash, PartialEq, Eq, Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Fa3VarlenAttentionKernelConfig {
    #[serde(deserialize_with = "de_backends")]
    pub backends: Vec<&'static str>,
    pub gpu_name: String,
    pub num_qo_heads: Dim,
    pub num_kv_heads: Dim,
    pub head_dim: Dim,
    /// Tokens per KV page. One that is not a multiple of 128 keys keeps FA3 off
    /// its TMA path.
    pub page_size: u32,
    #[compute_dtype]
    pub q_dtype: DType,
    #[kv_dtype]
    pub kv_dtype: DType,
    /// Tokens of the longest step that passes the fixed split cap (vLLM's
    /// `max_cudagraph_capture_size`). An engine without full graphs also prepares
    /// the batch inside every call, which this kind does not measure.
    pub graph_tokens: u32,
}

/// One scheduler step's requests as `(query_len, context_len)`, context
/// including the query, in the order the batch holds them.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Fa3VarlenAttentionKernelInput {
    pub query_context_pairs: Vec<(u32, u32)>,
}

impl SweepCoords for Fa3VarlenAttentionKernelInput {
    fn coords(&self) -> Coords {
        // `cache_coords` owns the projection, which needs the config. This view
        // reports the longest context.
        let (decodes, prefill) = counts(&self.query_context_pairs);
        let longest = self
            .query_context_pairs
            .iter()
            .map(|&(_, context)| context)
            .max()
            .unwrap_or(0);
        Coords::new([f64::from(decodes), f64::from(prefill), f64::from(longest)])
    }

    fn coord_field_names() -> &'static [&'static str] {
        &[
            "num_decode_requests",
            "prefill_tokens",
            "equivalent_context",
        ]
    }
}

impl Fa3VarlenAttentionKernelConfig {
    fn rows_per_token(&self) -> u32 {
        self.num_qo_heads.get() / self.num_kv_heads.get()
    }

    /// Whether a step of these counts is one the engine passes the fixed cap for.
    fn within_graph(&self, decodes: u32, prefill: u32) -> bool {
        decodes + prefill <= self.graph_tokens
    }

    /// The `num_splits` the engine passes.
    fn num_splits(&self, pairs: &[(u32, u32)]) -> u32 {
        let (decodes, prefill) = counts(pairs);
        if self.within_graph(decodes, prefill) {
            GRAPH_SPLITS
        } else {
            0
        }
    }

    /// The batch of a grid cell, `None` for the empty one.
    fn cell_pairs(&self, decodes: u32, coordinate: u32, context: u32) -> Option<Vec<(u32, u32)>> {
        canonical_pairs(
            self,
            decodes,
            self.prefill_tokens(decodes, coordinate),
            context,
        )
    }

    /// The most splits a request can take: the passed count, or FA3's own choice.
    fn split_cap(&self, pairs: &[(u32, u32)], sms: u32) -> u32 {
        if pairs.len() > PREPARE_MAX_REQUESTS {
            return 1;
        }
        match self.num_splits(pairs) {
            0 => {
                let longest_query = pairs.iter().map(|&(query, _)| query).max().unwrap_or(0);
                let longest_context = pairs.iter().map(|&(_, context)| context).max().unwrap_or(0);
                let m_blocks = (longest_query * self.rows_per_token()).div_ceil(TILE_M);
                split_heuristic(
                    self.num_kv_heads.get() * m_blocks,
                    longest_context.div_ceil(TILE_N as u32),
                    sms,
                )
            }
            passed => passed,
        }
    }

    /// Tokens of the longest chunk that packs into `m_blocks` M tiles.
    fn tokens_in(&self, m_blocks: u32) -> u32 {
        m_blocks * TILE_M / self.rows_per_token()
    }

    fn kv_bytes(&self, pairs: &[(u32, u32)]) -> f64 {
        let tokens: f64 = pairs.iter().map(|&(_, context)| f64::from(context)).sum();
        tokens
            * f64::from(2 * self.num_kv_heads.get() * self.head_dim.get())
            * f64::from(self.kv_dtype.size_bytes())
    }
}

/// heuristics.h `num_splits_heuristic` for causal attention: 1 when the M tiles
/// nearly fill the SMs or the context is short, else the smallest count within
/// 85% of the best occupancy.
fn split_heuristic(total_m_blocks: u32, kv_blocks: u32, sms: u32) -> u32 {
    if f64::from(total_m_blocks) >= 0.8 * f64::from(sms) || kv_blocks <= 4 {
        return 1;
    }
    let occupancy = |splits: u32| {
        let waves = f64::from(total_m_blocks * splits) / f64::from(sms);
        waves / waves.ceil()
    };
    let most = MAX_SPLITS.min(sms).min(kv_blocks);
    let best = (1..=most).map(occupancy).fold(0.0, f64::max);
    (1..=most)
        .find(|&splits| occupancy(splits) >= 0.85 * best)
        .unwrap_or(1)
}

/// Splits of each request (flash_prepare_scheduler.cu
/// `prepare_varlen_num_blocks_kernel`): its KV tiles over the tiles every SM gets
/// with a 10% margin, both rounded up to whole tiles.
fn request_splits(
    config: &Fa3VarlenAttentionKernelConfig,
    pairs: &[(u32, u32)],
    cap: u32,
    sms: u32,
) -> Vec<u32> {
    let tiles = |context: u32| context.div_ceil(TILE_N as u32);
    let total: u32 = pairs
        .iter()
        .map(|&(query, context)| {
            tiles(context) * (query * config.rows_per_token()).div_ceil(TILE_M)
        })
        .sum();
    let share = f64::from(total) * PREPARE_MARGIN * f64::from(config.num_kv_heads.get());
    let per_sm = (share / f64::from(sms)).ceil() as u32;
    pairs
        .iter()
        .map(|&(_, context)| tiles(context).div_ceil(per_sm).min(cap))
        .collect()
}

impl VarlenCall for Fa3VarlenAttentionKernelConfig {
    fn sms(&self) -> u32 {
        sm_count(&self.gpu_name).expect("validate_config checks the SM count")
    }

    fn num_kv_heads(&self) -> u32 {
        self.num_kv_heads.get()
    }

    fn max_model_len(&self) -> u32 {
        LONGEST_CONTEXT
    }

    fn window(&self) -> Option<u32> {
        None
    }

    /// Besides the knots, both sides of the two steps of an equal batch: the count
    /// that splits in two and fills the SMs once (`SMs / 2 KV heads`), and the one
    /// that fills them unsplit. Where decodes alone can carry a step past the graph,
    /// both sides of that step and one beyond.
    fn decode_axis(&self) -> Vec<u32> {
        let wave = (self.sms() / self.num_kv_heads.get()).max(1);
        let mut axis = DECODE_KNOTS.to_vec();
        axis.extend([wave / 2, wave / 2 + 1, wave, wave + 1]);
        let graph = self.graph_tokens;
        if graph < MAX_REQUESTS {
            axis.extend([graph, graph + 1, (2 * graph).clamp(graph + 1, MAX_REQUESTS)]);
        }
        axis.sort_unstable();
        axis.dedup();
        axis
    }

    fn context_top(&self) -> u32 {
        LONGEST_CONTEXT
    }

    /// Every chunk within the first M tile runs that one tile, and stays on its
    /// side of the longest graph step.
    fn prefill_coordinate(&self, decodes: u32, prefill: u32) -> u32 {
        let tile = prefill.max(self.tokens_in(1));
        match prefill {
            0 => 0,
            prefill if self.within_graph(decodes, prefill) => tile.min(self.graph_tokens - decodes),
            _ => tile,
        }
    }

    /// Padding slots of a graph step are empty requests: they have no tile and no
    /// part in the split rule.
    fn launched_requests(&self, pairs: &[(u32, u32)], _padded_requests: u32) -> u32 {
        pairs.len() as u32
    }

    fn schedule(&self) -> CtaSchedule {
        CtaSchedule::BatchOrder
    }

    fn shared_work_weight(&self) -> f64 {
        SHARED_WORK_WEIGHT
    }

    /// The split counts step with the context, so it is placed between grid points.
    fn context_axis(&self) -> Option<&'static [u32]> {
        Some(&CONTEXT_AXIS)
    }

    /// The points on the step's side of the longest graph step.
    fn prefill_axis(&self, decodes: u32, prefill: u32) -> Option<Vec<u32>> {
        let within = self.within_graph(decodes, prefill);
        let mut axis = prefill_axis(self);
        axis.retain(|&coordinate| (coordinate <= self.graph_tokens) == within);
        Some(axis)
    }

    /// The coordinates up to `graph_tokens` hold steps within the graph: at most
    /// the tokens the decodes leave of it, none once they fill it. The next one
    /// holds the shortest step past it. One token would be a decode, so a chunk has
    /// none or two.
    fn prefill_tokens(&self, decodes: u32, coordinate: u32) -> u32 {
        let left = self.graph_tokens.saturating_sub(decodes);
        if coordinate <= self.graph_tokens {
            match coordinate.min(left) {
                1 => 0,
                tokens => tokens,
            }
        } else if coordinate == self.graph_tokens + 1 {
            match coordinate.saturating_sub(decodes) {
                1 => 2,
                tokens => tokens,
            }
        } else {
            coordinate
        }
    }

    fn tiling(&self, pairs: &[(u32, u32)], _launched: u32, sms: u32) -> VarlenTiling {
        VarlenTiling {
            tile_rows: TILE_M,
            rows_per_token: self.rows_per_token(),
            splits: request_splits(self, pairs, self.split_cap(pairs, sms), sms),
        }
    }
}

/// 0, one M tile, then where a lone chunk goes to at most two splits, to one, and
/// where its M tiles fill the SMs once; both sides of the longest graph step,
/// whose longer neighbour runs another kernel; and the top. These are coordinates;
/// [`VarlenCall::prefill_tokens`] gives the tokens beside a number of decodes.
fn prefill_axis(config: &Fa3VarlenAttentionKernelConfig) -> Vec<u32> {
    let sms = config.sms();
    let per_tile = PREPARE_MARGIN * f64::from(config.num_kv_heads.get());
    let first_with = |splits: u32| {
        let m_blocks = (f64::from(sms) / (per_tile * f64::from(splits)) - 1e-9)
            .ceil()
            .max(1.0) as u32;
        config.tokens_in(m_blocks - 1) + 1
    };
    let mut axis = vec![
        0,
        config.tokens_in(1),
        first_with(2),
        first_with(1),
        config.tokens_in((sms / config.num_kv_heads.get()).max(1)),
        config.graph_tokens,
        config.graph_tokens + 1,
        PREFILL_TOP.max(2 * config.graph_tokens),
    ];
    axis.sort_unstable();
    axis.dedup();
    axis
}

pub struct Fa3VarlenAttentionSpec;

impl KernelSpec for Fa3VarlenAttentionSpec {
    type Config = Fa3VarlenAttentionKernelConfig;
    type Input = Fa3VarlenAttentionKernelInput;

    const KIND: KernelKind = "fa3_varlen_attention";
    const PAST_GRID: PastGrid<Self::Config, Self::Input> = PastGrid::Trend(Basis::Untested);

    fn validate_config(config: &Self::Config) -> anyhow::Result<()> {
        sm_count(&config.gpu_name)?;
        let (query, kv) = (config.num_qo_heads.get(), config.num_kv_heads.get());
        anyhow::ensure!(
            kv > 0 && query % kv == 0,
            "num_qo_heads must be a multiple of num_kv_heads, got {query}/{kv}"
        );
        anyhow::ensure!(
            query / kv <= TILE_M,
            "{query}/{kv} heads pack more rows per token than one tile holds"
        );
        anyhow::ensure!(
            config.graph_tokens > 0,
            "graph_tokens must be the largest capture size"
        );
        anyhow::ensure!(
            config.head_dim.get() > 192 && config.kv_dtype == DType::Fp8E4m3,
            "the {TILE_M} x {TILE_N} tile is that of an fp8 cache with a head dim over 192"
        );
        Ok(())
    }

    fn sweep_grid(config: &Self::Config) -> SweepGrid {
        SweepGrid::new(vec![
            Axis::values(config.decode_axis()),
            Axis::values(prefill_axis(config)),
            Axis::values(CONTEXT_AXIS),
        ])
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache3DLinear(Extrapolation::Sum)
    }

    fn cache_coords(config: &Self::Config, input: &Self::Input) -> Coords {
        Coords::new(project(config, &input.query_context_pairs, 0))
    }

    /// The empty batch, and batches past the KV bytes the runner builds.
    fn infeasible_mask(config: &Self::Config, grid: &SweepGrid) -> Vec<bool> {
        grid.expand_3d(|decodes, prefill, context| {
            config
                .cell_pairs(decodes as u32, prefill as u32, context as u32)
                .is_none_or(|pairs| config.kv_bytes(&pairs) > MAX_KV_BYTES)
        })
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        grid.expand_3d(|decodes, prefill, context| {
            // The empty-batch cell is masked; it gets a placeholder the engine drops.
            let pairs = config
                .cell_pairs(decodes as u32, prefill as u32, context as u32)
                .unwrap_or_else(|| vec![(1, 1)]);
            ArgsPayload::new()
                .with("backend", backend)
                .with("num_qo_heads", config.num_qo_heads.get())
                .with("num_kv_heads", config.num_kv_heads.get())
                .with("head_dim", config.head_dim.get())
                .with("page_size", config.page_size)
                .with("q_dtype", config.q_dtype.as_str())
                .with("kv_dtype", config.kv_dtype.as_str())
                .with("num_splits", config.num_splits(&pairs))
                .with("query_context_pairs", serde_json::json!(pairs))
        })
    }
}

register_kernel!(Fa3VarlenAttentionKernel, Fa3VarlenAttentionSpec);

#[cfg(test)]
mod tests {
    use super::*;

    /// 24 query / 4 KV heads of dim 256 over an fp8 cache of 1568-token pages.
    fn config() -> Fa3VarlenAttentionKernelConfig {
        Fa3VarlenAttentionKernelConfig {
            backends: vec!["vllm_fa3"],
            gpu_name: "NVIDIA H200".to_string(),
            num_qo_heads: 24.into(),
            num_kv_heads: 4.into(),
            head_dim: 256.into(),
            page_size: 1568,
            q_dtype: DType::Fp8E4m3,
            kv_dtype: DType::Fp8E4m3,
            graph_tokens: 2048,
        }
    }

    fn context_of(pairs: &[(u32, u32)]) -> f64 {
        project(&config(), pairs, 0)[2]
    }

    #[test]
    fn grid_stays_under_the_ceiling_and_holds_each_step() {
        let cfg = config();
        assert_eq!(cfg.decode_axis(), [0, 1, 4, 16, 17, 33, 34, 64, 128, 256]);
        assert_eq!(prefill_axis(&cfg), [0, 21, 299, 619, 704, 2048, 2049, 8192]);
        let grid = Fa3VarlenAttentionSpec::sweep_grid(&cfg);
        let mask = Fa3VarlenAttentionSpec::infeasible_mask(&cfg, &grid);
        let feasible = mask.iter().filter(|&&masked| !masked).count();
        assert!((400..=500).contains(&feasible), "{feasible} rows");
    }

    #[test]
    fn a_step_past_the_graph_passes_no_split_cap() {
        // Defect caught: rows of the other kernel. The engine passes 32 up to the
        // largest capture size and 0 past it; FA3 then does not split a chunk that
        // fills the SMs by itself.
        let cfg = config();
        assert_eq!(cfg.num_splits(&[(1, 900); 64]), 32);
        assert_eq!(cfg.num_splits(&[(2048, 2048)]), 32);
        assert_eq!(cfg.num_splits(&[(2049, 9000)]), 0);
        // The whole step counts, decodes included.
        assert_eq!(cfg.num_splits(&[(1, 900), (2047, 2047)]), 32);
        assert_eq!(cfg.num_splits(&[(1, 900), (2048, 2048)]), 0);
        assert_eq!(cfg.num_splits(&[(1, 900); 2048]), 32);
        assert_eq!(cfg.num_splits(&[(1, 900); 2049]), 0);
        assert_eq!(cfg.split_cap(&[(2049, 9000)], 132), 1);
        // One short decode of 4 KV heads: 29 splits reach 85% of the SMs' best occupancy.
        assert_eq!(split_heuristic(4, 64, 132), 29);
        assert_eq!(split_heuristic(4, 4, 132), 1);
    }

    #[test]
    fn grid_batches_project_to_their_own_cell() {
        // Defect caught: a measured batch priced from its neighbours.
        let cfg = config();
        let grid = Fa3VarlenAttentionSpec::sweep_grid(&cfg);
        let mask = Fa3VarlenAttentionSpec::infeasible_mask(&cfg, &grid);
        let cells = grid.expand_3d(|decodes, prefill, context| [decodes, prefill, context]);
        for (cell, masked) in cells.into_iter().zip(mask) {
            // Below one tile the work does not depend on the context.
            if masked || cell[2] < TILE_N {
                continue;
            }
            let pairs = cfg
                .cell_pairs(cell[0] as u32, cell[1] as u32, cell[2] as u32)
                .unwrap();
            let got = project(&cfg, &pairs, 0);
            assert_eq!(got[..2], cell[..2]);
            // Within one KV tile the model is flat.
            assert!((got[2] - cell[2]).abs() < TILE_N, "{cell:?} -> {got:?}");
        }
    }

    #[test]
    fn a_step_is_read_from_rows_of_its_own_split_count() {
        // Defect caught: a step just past the graph averaged with rows inside it, or
        // the reverse. The boundary is the whole step's tokens, so it moves along the
        // prefill axis with the decodes.
        for graph_tokens in [64, 100, 512, 2048] {
            let cfg = Fa3VarlenAttentionKernelConfig {
                graph_tokens,
                ..config()
            };
            let decode_axis = cfg.decode_axis();
            let prefill_axis = prefill_axis(&cfg);
            let around = |axis: &[u32], at: f64| {
                let hi = axis.iter().position(|&point| f64::from(point) >= at - 1e-9);
                let hi = hi.unwrap_or(axis.len() - 1);
                let on = (f64::from(axis[hi]) - at).abs() < 1e-9 || hi == 0;
                if on {
                    vec![axis[hi]]
                } else {
                    vec![axis[hi - 1], axis[hi]]
                }
            };
            for decodes in [
                0, 1, 7, 40, 63, 64, 90, 100, 101, 110, 200, 256, 511, 512, 513, 900,
            ] {
                let left = graph_tokens.saturating_sub(decodes);
                for prefill in [
                    0,
                    2,
                    10,
                    300,
                    1000,
                    1990,
                    left,
                    left + 1,
                    left + 2,
                    left + 700,
                ] {
                    if prefill == 1 || decodes + prefill == 0 {
                        continue;
                    }
                    let mut pairs = vec![(1, 3000); decodes as usize];
                    if prefill > 0 {
                        pairs.push((prefill, prefill + 1500));
                    }
                    let [at_decodes, at_prefill, _] = project(&cfg, &pairs, 0);
                    for &d in &around(&decode_axis, at_decodes) {
                        for &p in &around(&prefill_axis, at_prefill) {
                            // The empty cell costs nothing whatever the count.
                            let Some(cell) = cfg.cell_pairs(d, p, 3000) else {
                                continue;
                            };
                            assert_eq!(
                                cfg.num_splits(&cell),
                                cfg.num_splits(&pairs),
                                "graph {graph_tokens}, {decodes} decodes + {prefill}: cell {d} x {p}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_longest_graph_step_moves_with_the_decodes() {
        // Defect caught: a row of 2048 prefill tokens beside 64 decodes measured as a
        // graph step. The engine passes 0 for its 2112 tokens.
        let cfg = config();
        let tokens = |decodes, coordinate| cfg.prefill_tokens(decodes, coordinate);
        assert_eq!([tokens(0, 2048), tokens(0, 2049)], [2048, 2049]);
        assert_eq!([tokens(64, 2048), tokens(64, 2049)], [1984, 1985]);
        assert_eq!([tokens(64, 704), tokens(64, 8192)], [704, 8192]);
        // The graph full of decodes, one token short of full, and past it.
        assert_eq!([tokens(2048, 21), tokens(2048, 2049)], [0, 2]);
        assert_eq!([tokens(2047, 21), tokens(2047, 2049)], [0, 2]);
        assert_eq!(tokens(2049, 2049), 0);
        let at = |decodes: usize, prefill: u32| {
            let mut pairs = vec![(1, 3000); decodes];
            pairs.push((prefill, prefill + 1500));
            project(&cfg, &pairs, 0)[1]
        };
        assert_eq!([at(64, 1984), at(64, 1985)], [2048.0, 2049.0]);
        assert_eq!([at(1, 2047), at(1, 2048)], [2048.0, 2049.0]);
    }

    #[test]
    fn many_short_prompts_are_not_one_long_chunk() {
        // Defect caught: the triangle of one 8192-token chunk charged to 64 fresh
        // prompts of 128, whose work is below that of the shortest step past the graph.
        let at = |count: usize| project(&config(), &vec![(128, 128); count], 0);
        assert_eq!(at(64), [0.0, 2049.0, 1.0]);
        let [_, prefill, context] = at(8);
        assert!(prefill < 1024.0 && context == 1.0, "{prefill}");
        // One chunk is itself.
        assert_eq!(project(&config(), &[(1024, 1024)], 0)[2], 1.0);
        assert_eq!(project(&config(), &[(2048, 2048)], 0), [0.0, 2048.0, 1.0]);
    }

    #[test]
    fn splits_follow_whole_tiles_as_the_device_counts_them() {
        // Defect caught: splits from fractional tiles. 34 tiles over a share of
        // 17.4, which the device rounds up to 18, make two splits, not three.
        let mut pairs = Vec::new();
        for _ in 0..8 {
            pairs.extend([(1, 500), (1, 1260), (1, 2280), (1, 4320)]);
        }
        let splits = request_splits(&config(), &pairs, GRAPH_SPLITS, 132);
        assert_eq!(splits[..4], [1, 1, 1, 2]);
    }

    #[test]
    fn a_batch_of_many_lengths_costs_more_than_one_long_request() {
        // Defect caught: a key of (batch, longest, total), which cannot tell these
        // two batches of 64 requests apart. The first has eight near the longest.
        let mut lengths = Vec::new();
        for _ in 0..8 {
            lengths.extend([200, 400, 800, 1000, 1300, 1600, 2400, 4000]);
        }
        let spread: Vec<(u32, u32)> = lengths.iter().map(|&context| (1, context)).collect();
        let rest = (lengths.iter().sum::<u32>() - 4000) / 63;
        let mut even = vec![(1, rest); 64];
        even[0] = (1, 4000);
        assert!(
            context_of(&spread) > 1.2 * context_of(&even),
            "{} {}",
            context_of(&spread),
            context_of(&even)
        );
    }

    #[test]
    fn a_long_request_costs_more_at_the_end_of_the_batch() {
        // Defect caught: a model that sorts the tiles. FA3 hands them out in batch
        // order, so the last request starts when an SM comes free.
        let mut first = vec![(1, 1000); 80];
        first[0] = (1, 9000);
        let mut last = first.clone();
        last.reverse();
        assert!(
            context_of(&last) > 1.1 * context_of(&first),
            "{} {}",
            context_of(&last),
            context_of(&first)
        );
    }

    #[test]
    fn the_payload_is_the_python_schema() {
        let cfg = config();
        let grid = SweepGrid::new(vec![vec![2.0], vec![2048.0, 2049.0], vec![2112.0]]);
        let rows = Fa3VarlenAttentionSpec::enumerate(&cfg, &grid, "vllm_fa3");
        for (row, prefill, num_splits) in [(&rows[0], 2046, 32), (&rows[1], 2047, 0)] {
            assert_eq!(
                serde_json::to_value(row.fields()).unwrap(),
                serde_json::json!({
                    "backend": "vllm_fa3", "num_qo_heads": 24, "num_kv_heads": 4, "head_dim": 256, "page_size": 1568,
                    "q_dtype": "fp8_e4m3", "kv_dtype": "fp8_e4m3", "num_splits": num_splits,
                    "query_context_pairs": [[1, 2112], [1, 2112], [prefill, 2111 + prefill]],
                })
            );
        }
    }
}
