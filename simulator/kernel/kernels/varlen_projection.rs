//! The cache projection shared by kinds that cost ONE FlashAttention varlen
//! forward over a whole scheduler step (decode and prefill requests in one
//! call): FA4 on SM100, FA3 on SM90.
//!
//! The runtime input is the exact `query_context_pairs` batch (context
//! including the query) plus the request count a FULL CUDA graph launches over.
//! It projects to three cache coordinates:
//!
//! - `num_decode_requests`: requests with one query token, plus graph padding
//!   slots (they are decode-shaped and change the launch the same way);
//! - `prefill_tokens`: query tokens of the other requests, through the kind's
//!   `prefill_coordinate` rule;
//! - `equivalent_context`: the context `C` at which the canonical batch with the
//!   same two counts has the same modelled makespan as the real batch. The
//!   canonical batch is `num_decode_requests` decodes at context `C` and, when
//!   `prefill_tokens > 0`, one chunk of `prefill_tokens` with prefix
//!   `min(C - 1, max_model_len - prefill_tokens)`.
//!
//! The makespan model counts KV tiles (128 keys) per CTA: one CTA per (request,
//! KV head, M tile, split), the M tile holding the kind's `tile_rows` packed
//! query rows, a sliding-window tile reading only its window. A CTA costs its tiles
//! over its split count plus a fixed overhead, and the launch lasts
//! `max(longest CTA, total / SMs)` plus a quarter of `total / SMs` for the
//! bandwidth the CTAs share. Where it is monotone in `C` the projection is exact
//! on every canonical point, and a heterogeneous batch maps to the uniform
//! context that keeps the same critical path: a single-wave batch follows its
//! longest request, a many-wave batch its total work.
//!
//! A window layer can opt into a ragged segment past `context_top`
//! ([`VarlenCall::ragged_short_context`]): FA4 splits each request by its
//! FULL context while a split reads only the window, so beside one long
//! request the short ones stay unsplit and read the whole window in one CTA.
//! No uniform batch reaches that critical path; the segment's end
//! (`max_model_len`) holds the batch that does (see [`canonical_pairs`]).
//!
//! Between two grid decode counts the decode coordinate is placed by the same
//! CTA model counted in whole waves of one CTA per SM (`decode_coordinate`), so a
//! wave or split-count step lands where it happens instead of being averaged
//! across the cell. A kind with a `prefill_axis` has its prefill coordinate
//! placed the same way, between the grid points of the kernel its step runs.
//!
//! The SM count is the config's GPU's ([`VarlenCall::sms`]). FA4 reads the
//! device's own (flash-attention `cute/prepare_scheduler.py`
//! `get_device_multiprocessor_count`, `cute/interface.py` `_get_fwd_config`), and
//! one CTA is resident per SM.
//!
//! What differs between call sites (the split rule, the query tiling, the
//! window, which steps a graph pads, the grid axes) is the kind's
//! [`VarlenCall`] implementation.

/// The work unit: one KV tile of 128 keys.
const TILE_N: f64 = 128.0;
/// Per-CTA prologue/epilogue cost in KV-tile units. Chosen, not fitted: like
/// [`SHARED_WORK_WEIGHT`] it only steers which uniform batch stands for a mixed
/// one, and no measured set separates the two yet.
const CTA_OVERHEAD_TILES: f64 = 1.0;
/// Weight of the per-SM share of all work on top of the critical path: CTAs
/// share HBM and L2, so work off the critical path still slows it. It also
/// keeps the model strictly increasing where the critical path is flat (a
/// sliding-window prefill chunk beside short decodes).
const SHARED_WORK_WEIGHT: f64 = 0.25;
/// Contexts on the grid sit half a KV tile past a tile boundary (`128 k + 64`):
/// a real context is rarely tile-aligned, and an aligned one reads one KV tile
/// fewer (B200 local decode: 18.7 us at 1024 keys, 20.8 us at 6000).
pub(crate) const CONTEXT_TILE_OFFSET: u32 = 64;
const BISECTION_STEPS: usize = 48;

/// How one call site launches FlashAttention over a batch.
pub(crate) struct VarlenTiling {
    /// Packed query rows per M tile.
    pub tile_rows: u32,
    /// Packed rows of one query token: query heads per KV head.
    pub rows_per_token: u32,
    /// KV splits of each request, in batch order.
    pub splits: Vec<u32>,
}

/// How the SMs take the CTAs of a launch that has more of them than SMs, which
/// is what the model charges past the longest one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CtaSchedule {
    /// The continuous `max(longest, total / SMs)` ([`makespan`]).
    Even,
    /// Whole waves, longest first ([`wave_makespan`]): prices a canonical batch
    /// of more CTAs than SMs at its real two-wave length, and a ragged batch at
    /// its longest CTA with the short ones filling the rest.
    Waves,
    /// Each SM takes the next CTA in batch order when it finishes one
    /// ([`queue_makespan`]): a long request late in the batch starts late. The
    /// CTAs are the device's own, of whole KV tiles ([`dispatched_works`]).
    BatchOrder,
}

/// The call-specific rules of one varlen call site.
pub(crate) trait VarlenCall {
    /// SMs of the GPU the call runs on.
    fn sms(&self) -> u32;
    fn num_kv_heads(&self) -> u32;
    fn max_model_len(&self) -> u32;
    /// Keys a query sees, itself included, on a sliding-window layer; `None`
    /// for full causal attention.
    fn window(&self) -> Option<u32>;
    /// Decode-request counts on the grid.
    fn decode_axis(&self) -> Vec<u32>;
    /// The top of the context axis, where the longest batch lands.
    fn context_top(&self) -> u32;
    /// The query tokens that stand for the `prefill` ones of a step with
    /// `decodes` decodes: the cache coordinate, for a call without a
    /// [`VarlenCall::prefill_axis`].
    fn prefill_coordinate(&self, decodes: u32, prefill: u32) -> u32;
    /// Requests the call is launched over: `pairs.len()`, or the graph-padded
    /// size when this step runs from a FULL CUDA graph (padding slots are
    /// zero-length requests that add no CTA work).
    fn launched_requests(&self, pairs: &[(u32, u32)], padded_requests: u32) -> u32;
    /// The schedule the context inversion charges.
    fn schedule(&self) -> CtaSchedule {
        CtaSchedule::Even
    }

    /// Weight of the per-SM share of all work on top of the critical path.
    fn shared_work_weight(&self) -> f64 {
        SHARED_WORK_WEIGHT
    }

    /// The contexts on the grid, for a call whose model steps with the context (a
    /// split count that follows whole tiles). A context between two of them is then
    /// placed where the model puts it between the two rows the cache reads, and
    /// past the last one on their line. `None` inverts the model at every context.
    fn context_axis(&self) -> Option<&'static [u32]> {
        None
    }

    /// The prefill coordinates on the grid that a step of these counts lies
    /// between, for a call that wants a count placed there by the CTA model;
    /// `None` keeps the count itself. A call that runs one of two kernels by the
    /// size of the step returns the points of the step's own kernel, so that no
    /// step is interpolated between the two.
    fn prefill_axis(&self, _decodes: u32, _prefill: u32) -> Option<Vec<u32>> {
        None
    }

    /// Prefill tokens of the canonical batch at a coordinate of the prefill axis
    /// beside `decodes` decodes.
    fn prefill_tokens(&self, _decodes: u32, coordinate: u32) -> u32 {
        coordinate
    }

    /// Contexts after which the canonical batch's modelled makespan drops (a
    /// split count switching on with the context): the inversion takes the
    /// first segment between them that reaches the target. Empty where the
    /// model is monotone in the context.
    fn context_breaks(&self, _decodes: u32, _prefill: u32) -> Vec<u32> {
        Vec::new()
    }

    /// Opt-in (default `None`): the context of the short requests in the
    /// ragged canonical batch that ends a segment from `context_top` to
    /// `max_model_len` (see [`ragged_segment`]). A call whose split count
    /// follows each request's full context while its CTAs read only a
    /// window returns the first context that fills the window.
    fn ragged_short_context(&self) -> Option<u32> {
        None
    }

    /// The tile shape and per-request split counts of a launch over `pairs`
    /// padded to `launched` requests, on a GPU of `sms` SMs.
    fn tiling(&self, pairs: &[(u32, u32)], launched: u32, sms: u32) -> VarlenTiling;
}

/// `(decode requests, prefill query tokens)`.
pub(crate) fn counts(pairs: &[(u32, u32)]) -> (u32, u32) {
    let decodes = pairs.iter().filter(|&&(query, _)| query == 1).count() as u32;
    let prefill = pairs
        .iter()
        .filter(|&&(query, _)| query > 1)
        .map(|&(query, _)| query)
        .sum();
    (decodes, prefill)
}

/// Every CTA's modelled work in KV-tile units (see the module doc).
/// `launched` is the batch the split rule sees: `pairs.len()`, or the
/// graph-padded size (the padding slots add no CTA work).
fn cta_works<C: VarlenCall>(call: &C, pairs: &[(u32, u32)], launched: u32, sms: u32) -> Vec<f64> {
    assert!(!pairs.is_empty(), "query_context_pairs must be non-empty");
    let VarlenTiling {
        tile_rows,
        rows_per_token,
        splits,
    } = call.tiling(pairs, launched, sms);
    debug_assert_eq!(splits.len(), pairs.len());
    let kv_heads = call.num_kv_heads();
    let window = call.window().map(f64::from);

    let mut works = Vec::new();
    for (&(query, context), &splits) in pairs.iter().zip(&splits) {
        assert!(
            query > 0 && query <= context,
            "each pair needs 0 < query <= context"
        );
        let copies = (splits * kv_heads) as usize;
        let prefix = f64::from(context - query);
        // A tile boundary may fall inside a token's packed rows.
        let token = |row: u32| f64::from(row) / f64::from(rows_per_token);
        for tile in 0..(query * rows_per_token).div_ceil(tile_rows) {
            let first = prefix + token(tile * tile_rows);
            let end = prefix + token((tile + 1) * tile_rows).min(f64::from(query));
            let start = match window {
                Some(window) => (first + 1.0 - window).max(0.0),
                None => 0.0,
            };
            let cta = (end - start) / TILE_N / f64::from(splits) + CTA_OVERHEAD_TILES;
            works.extend(std::iter::repeat_n(cta, copies));
        }
    }
    works
}

/// Every CTA's work in the order the SMs take them, in whole KV tiles, for a call
/// without a window. FA3 (tile_scheduler.hpp `tile_idx_to_work_tile`) goes through
/// a request's M tiles from the last, which reads the most keys, to the first: for
/// each KV head and split, or, unsplit, for all heads together. Each split holds
/// `ceil(tiles / splits)` of the request's KV tiles and the last one what is left;
/// a CTA reads those of them its M tile sees.
fn dispatched_works<C: VarlenCall>(
    call: &C,
    pairs: &[(u32, u32)],
    launched: u32,
    sms: u32,
) -> Vec<f64> {
    let VarlenTiling {
        tile_rows,
        rows_per_token,
        splits,
    } = call.tiling(pairs, launched, sms);
    let kv_heads = call.num_kv_heads();
    let kv_tile = TILE_N as u32;
    let mut works = Vec::new();
    for (&(query, context), &splits) in pairs.iter().zip(&splits) {
        let per_split = context.div_ceil(kv_tile).div_ceil(splits);
        let work = |m_tile: u32, split: u32| {
            let last_token = ((m_tile + 1) * tile_rows)
                .div_ceil(rows_per_token)
                .min(query);
            let seen = (context - query + last_token).div_ceil(kv_tile);
            let read = seen.saturating_sub(split * per_split).min(per_split);
            f64::from(read) + CTA_OVERHEAD_TILES
        };
        let m_tiles = (query * rows_per_token).div_ceil(tile_rows);
        if splits == 1 {
            for m_tile in (0..m_tiles).rev() {
                works.extend(std::iter::repeat_n(work(m_tile, 0), kv_heads as usize));
            }
        } else {
            for _head in 0..kv_heads {
                for split in 0..splits {
                    works.extend((0..m_tiles).rev().map(|m_tile| work(m_tile, split)));
                }
            }
        }
    }
    works
}

/// Modelled makespan: `max(longest CTA, total / SMs)` plus the shared
/// share. Continuous in every context; the context projection inverts it.
pub(crate) fn makespan<C: VarlenCall>(
    call: &C,
    pairs: &[(u32, u32)],
    launched: u32,
    sms: u32,
) -> f64 {
    let works = cta_works(call, pairs, launched, sms);
    let longest = works.iter().copied().fold(0.0, f64::max);
    let per_sm = works.iter().sum::<f64>() / f64::from(sms);
    longest.max(per_sm) + call.shared_work_weight() * per_sm
}

/// Modelled makespan with whole CTA waves: CTAs longest first, each wave of
/// `sms` lasting as long as its first. It carries the steps a batch-size change
/// makes (another wave, a different split count), which the decode-count
/// coordinate follows between grid points.
fn wave_makespan<C: VarlenCall>(call: &C, pairs: &[(u32, u32)], launched: u32, sms: u32) -> f64 {
    let mut works = cta_works(call, pairs, launched, sms);
    works.sort_unstable_by(|lhs, rhs| rhs.total_cmp(lhs));
    let waves = works.iter().step_by(sms as usize).sum::<f64>();
    waves + call.shared_work_weight() * works.iter().sum::<f64>() / f64::from(sms)
}

/// Modelled makespan with every SM taking the next CTA in batch order as soon
/// as it is free.
fn queue_makespan<C: VarlenCall>(call: &C, pairs: &[(u32, u32)], launched: u32, sms: u32) -> f64 {
    let works = dispatched_works(call, pairs, launched, sms);
    let mut free_at = std::collections::BinaryHeap::with_capacity(sms as usize);
    let mut last = 0.0_f64;
    for &work in &works {
        let start = if free_at.len() < sms as usize {
            0.0
        } else {
            let std::cmp::Reverse(Ordered(time)) = free_at.pop().expect("a launch has SMs");
            time
        };
        last = last.max(start + work);
        free_at.push(std::cmp::Reverse(Ordered(start + work)));
    }
    last + call.shared_work_weight() * works.iter().sum::<f64>() / f64::from(sms)
}

/// A finite time as a heap key.
#[derive(PartialEq)]
struct Ordered(f64);

impl Eq for Ordered {}

impl PartialOrd for Ordered {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Ordered {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// The makespan that carries the steps between two grid counts.
fn stepped_makespan<C: VarlenCall>(call: &C, pairs: &[(u32, u32)], launched: u32, sms: u32) -> f64 {
    match call.schedule() {
        CtaSchedule::Even | CtaSchedule::Waves => wave_makespan(call, pairs, launched, sms),
        CtaSchedule::BatchOrder => queue_makespan(call, pairs, launched, sms),
    }
}

/// The decode-count coordinate. On the grid it is the count; between two grid
/// counts it is placed where the wave model of the canonical batch puts it, so
/// a step (another CTA wave, a split count changing with the batch) lands where
/// it happens rather than being spread over the cell.
pub(crate) fn decode_coordinate<C: VarlenCall>(
    call: &C,
    decodes: u32,
    prefill: u32,
    context: f64,
    sms: u32,
) -> f64 {
    let model = |count: u32| {
        let prefill = tokens_beside(call, decodes, prefill, count);
        canonical_step(call, count, prefill, context, sms)
    };
    let axis: Vec<_> = call.decode_axis().iter().map(|&n| (n, n)).collect();
    placed(&axis, decodes, model)
}

/// The prefill tokens that sit beside `other` decodes where `prefill` sits
/// beside `decodes`: the same share of the way between two grid points.
fn tokens_beside<C: VarlenCall>(call: &C, decodes: u32, prefill: u32, other: u32) -> u32 {
    let Some(axis) = call.prefill_axis(decodes, prefill) else {
        return prefill;
    };
    let tokens = |decodes: u32| axis.iter().map(move |&at| call.prefill_tokens(decodes, at));
    let here: Vec<u32> = tokens(decodes).collect();
    let there: Vec<u32> = tokens(other).collect();
    match here.iter().position(|&grid| grid >= prefill) {
        None => prefill,
        Some(hi) if here[hi] == prefill || hi == 0 => there[hi],
        Some(hi) => {
            let share = f64::from(prefill - here[hi - 1]) / f64::from(here[hi] - here[hi - 1]);
            let (lo, hi) = (f64::from(there[hi - 1]), f64::from(there[hi]));
            (lo + share * (hi - lo)).round() as u32
        }
    }
}

/// The prefill coordinate: the count, or where the model of the canonical batch
/// puts it between two counts of the call's [`VarlenCall::prefill_axis`].
fn prefill_position<C: VarlenCall>(
    call: &C,
    decodes: u32,
    prefill: u32,
    context: f64,
    sms: u32,
) -> f64 {
    let Some(axis) = call.prefill_axis(decodes, prefill) else {
        return f64::from(prefill);
    };
    let axis: Vec<_> = axis
        .into_iter()
        .map(|at| (at, call.prefill_tokens(decodes, at)))
        .collect();
    // Without decodes the axis' zero is the empty batch, which costs nothing.
    let model = |count: u32| match decodes + count {
        0 => 0.0,
        _ => canonical_step(call, decodes, count, context, sms),
    };
    placed(&axis, prefill, model)
}

/// The stepped model of the canonical batch at a context between grid points.
fn canonical_step<C: VarlenCall>(
    call: &C,
    decodes: u32,
    prefill: u32,
    context: f64,
    sms: u32,
) -> f64 {
    if let Some(axis) = call.context_axis() {
        let (lo, hi) = around(axis, |at| f64::from(at) >= context);
        let at = |context: u32| {
            let pairs = canonical_pairs(call, decodes, prefill, context)
                .expect("a grid neighbour of a non-empty batch is non-empty");
            stepped_makespan(call, &pairs, pairs.len() as u32, sms)
        };
        let share = (context - f64::from(lo)) / f64::from(hi - lo);
        return at(lo) + share * (at(hi) - at(lo));
    }
    segment_model(call, decodes, prefill, context, |pairs, launched| {
        stepped_makespan(call, pairs, launched, sms)
    })
    .unwrap_or_else(|| {
        let pairs = canonical_pairs(call, decodes, prefill, context.round() as u32)
            .expect("a grid neighbour of a non-empty batch is non-empty");
        stepped_makespan(call, &pairs, pairs.len() as u32, sms)
    })
}

/// The two neighbouring points of `axis` that end at the first one `reaches` holds
/// for: the first two when that is the first point, the last two when it is none.
fn around(axis: &[u32], reaches: impl Fn(u32) -> bool) -> (u32, u32) {
    let hi = axis
        .iter()
        .position(|&at| reaches(at))
        .unwrap_or(axis.len() - 1)
        .max(1);
    (axis[hi - 1], axis[hi])
}

/// The coordinate of `count` on `axis`, its `(coordinate, count)` grid points:
/// a grid point's own, the count past the axis, else where `model` puts it
/// between its two neighbours.
fn placed(axis: &[(u32, u32)], count: u32, model: impl Fn(u32) -> f64) -> f64 {
    let Some(hi_index) = axis.iter().position(|&(_, grid)| grid >= count) else {
        return f64::from(count);
    };
    let (hi_at, hi) = axis[hi_index];
    if hi == count {
        return f64::from(hi_at);
    }
    if hi_index == 0 {
        return f64::from(count);
    }
    let (lo_at, lo) = axis[hi_index - 1];
    let (m_lo, m, m_hi) = (model(lo), model(count), model(hi));
    let linear = f64::from(count - lo) / f64::from(hi - lo);
    let t = if m_hi - m_lo > 1e-9 {
        ((m - m_lo) / (m_hi - m_lo)).clamp(0.0, 1.0)
    } else {
        linear
    };
    // Where the model is linear across the cell, keep the count itself exact.
    if (t - linear).abs() < 1e-6 && (lo_at, hi_at) == (lo, hi) {
        return f64::from(count);
    }
    f64::from(lo_at) + t * f64::from(hi_at - lo_at)
}

/// The ragged segment `(context_top, max_model_len, short context)` when the
/// call opts in and the context axis has room past its top.
fn ragged_segment<C: VarlenCall>(call: &C) -> Option<(u32, u32, u32)> {
    let short = call.ragged_short_context()?;
    let (top, end) = (call.context_top(), call.max_model_len());
    (top < end && short < top).then_some((top, end, short))
}

/// The canonical batch at a grid point; `None` for the empty batch. Its
/// prefill tokens are one chunk, however many requests they came from.
///
/// At the end of a ragged segment (`max_model_len`, [`ragged_segment`]) one
/// decode, the anchor, holds `max_model_len` keys and the other decodes and
/// the chunk's prefix the short context: the anchor's KV blocks dominate
/// the per-SM share the split rule divides by, so the short requests run
/// unsplit over their whole window while the anchor splits. A batch without
/// a decode has no anchor and keeps the uniform batch.
pub(crate) fn canonical_pairs<C: VarlenCall>(
    call: &C,
    decodes: u32,
    prefill: u32,
    context: u32,
) -> Option<Vec<(u32, u32)>> {
    if decodes == 0 && prefill == 0 {
        return None;
    }
    let max_model_len = call.max_model_len();
    let context = context.clamp(1, max_model_len);
    if let Some((_, end, short)) = ragged_segment(call) {
        if context == end && decodes > 0 {
            let mut pairs = vec![(1, end)];
            pairs.extend(std::iter::repeat_n((1, short), decodes as usize - 1));
            if prefill > 0 {
                let prefix = (short - 1).min(max_model_len.saturating_sub(prefill));
                pairs.push((prefill, prefix + prefill));
            }
            return Some(pairs);
        }
    }
    let mut pairs = vec![(1, context); decodes as usize];
    if prefill > 0 {
        let prefix = (context - 1).min(max_model_len.saturating_sub(prefill));
        pairs.push((prefill, prefix + prefill));
    }
    Some(pairs)
}

/// The canonical model inside a ragged segment: the cache interpolates
/// linearly between the segment's two ends, which hold different batches, so
/// the model there is the same blend of their modelled costs. `None` outside
/// a segment.
fn segment_model<C: VarlenCall>(
    call: &C,
    decodes: u32,
    prefill: u32,
    context: f64,
    cost: impl Fn(&[(u32, u32)], u32) -> f64,
) -> Option<f64> {
    let (top, end, _) = ragged_segment(call)?;
    if context <= f64::from(top) {
        return None;
    }
    let at = |context: u32| {
        let pairs = canonical_pairs(call, decodes, prefill, context)
            .expect("a non-empty batch has a canonical batch");
        cost(&pairs, pairs.len() as u32)
    };
    let t = ((context - f64::from(top)) / f64::from(end - top)).min(1.0);
    Some(at(top) * (1.0 - t) + at(end) * t)
}

/// The cache coordinates of a real batch launched over `padded_requests`
/// slots (see the module doc; 0 = unpadded).
pub(crate) fn project<C: VarlenCall>(
    call: &C,
    pairs: &[(u32, u32)],
    padded_requests: u32,
) -> [f64; 3] {
    // Several prefill requests in one step are projected as one chunk of their
    // summed query tokens. The real batch can have less work than that chunk at
    // C = 1 (eight fresh 256-token prompts against one 2048-token chunk): the
    // context clamps to C = 1, and a call with a prefill axis takes the shorter
    // chunk of equal work. Known limit: without one the step is overpriced.
    let sms = call.sms();
    let (decodes, prefill) = counts(pairs);
    let prefill = call.prefill_coordinate(decodes, prefill);
    let launched = call.launched_requests(pairs, padded_requests);
    // Padding slots are decode-shaped: the canonical batch of `decodes +
    // padding` decodes is launched over the same `launched` requests.
    let decodes = decodes + (launched - pairs.len() as u32);
    let context = equivalent_context(call, pairs, launched, decodes, prefill, sms);
    let prefill = match context {
        1.0 => shorter_chunk(call, pairs, launched, decodes, prefill, sms),
        _ => prefill,
    };
    [
        decode_coordinate(call, decodes, prefill, context, sms),
        prefill_position(call, decodes, prefill, context, sms),
        context,
    ]
}

/// The makespan the context inversion charges.
fn scheduled_makespan<C: VarlenCall>(
    call: &C,
    pairs: &[(u32, u32)],
    launched: u32,
    sms: u32,
) -> f64 {
    match call.schedule() {
        CtaSchedule::Even => makespan(call, pairs, launched, sms),
        CtaSchedule::Waves => wave_makespan(call, pairs, launched, sms),
        CtaSchedule::BatchOrder => queue_makespan(call, pairs, launched, sms),
    }
}

/// The prefill tokens, at most `prefill`, whose chunk without a prefix has the
/// real batch's makespan beside `decodes` one-token contexts. It stays among the
/// grid points of the step's own kernel ([`VarlenCall::prefill_axis`]).
fn shorter_chunk<C: VarlenCall>(
    call: &C,
    pairs: &[(u32, u32)],
    launched: u32,
    decodes: u32,
    prefill: u32,
    sms: u32,
) -> u32 {
    let Some(axis) = call.prefill_axis(decodes, prefill) else {
        return prefill;
    };
    let target = scheduled_makespan(call, pairs, launched, sms);
    let cost = |prefill: u32| {
        let pairs = canonical_pairs(call, decodes, prefill, 1).expect("the chunk is not empty");
        scheduled_makespan(call, &pairs, pairs.len() as u32, sms)
    };
    let shortest = axis
        .iter()
        .map(|&at| call.prefill_tokens(decodes, at))
        .find(|&tokens| tokens > 0)
        .unwrap_or(prefill);
    let (mut lo, mut hi) = (shortest, prefill);
    if lo >= hi || cost(hi) <= target {
        return prefill;
    }
    if cost(lo) >= target {
        return lo;
    }
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if cost(mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi
}

/// The context at which the canonical batch has the real batch's makespan.
fn equivalent_context<C: VarlenCall>(
    call: &C,
    pairs: &[(u32, u32)],
    launched: u32,
    decodes: u32,
    prefill: u32,
    sms: u32,
) -> f64 {
    let cost = |pairs: &[(u32, u32)], launched: u32| scheduled_makespan(call, pairs, launched, sms);
    let target = cost(pairs, launched);
    let canonical = |context: f64| {
        let pairs = canonical_pairs(call, decodes, prefill, context.round() as u32)
            .expect("a non-empty batch has a canonical batch");
        cost(&pairs, pairs.len() as u32)
    };
    if let Some(axis) = call.context_axis() {
        let modelled = |context: u32| canonical(f64::from(context));
        if target <= modelled(axis[0]) {
            return f64::from(axis[0]);
        }
        let (lo, hi) = around(axis, |at| modelled(at) >= target);
        let (at_lo, at_hi) = (modelled(lo), modelled(hi));
        let context = f64::from(lo) + (target - at_lo) / (at_hi - at_lo) * f64::from(hi - lo);
        return context.min(f64::from(call.context_top()));
    }
    // Fractional contexts: the model is linear in the context between integer
    // points, so interpolate there to keep the projection continuous.
    let model = |context: f64| {
        if let Some(cost) = segment_model(call, decodes, prefill, context, cost) {
            return cost;
        }
        let lo = context.floor();
        let t = context - lo;
        canonical(lo) * (1.0 - t) + canonical(lo + 1.0) * t
    };
    let mut lo = 1.0_f64;
    if target <= model(lo) {
        return lo;
    }
    // The first segment between breaks (or the whole axis) whose end reaches
    // the target; the model is monotone inside each segment. A segment that
    // ends flat at the target is searched for where it reaches it; at the
    // axis top a batch as long as that, or longer, takes the top. A ragged
    // segment continues the axis past `context_top` to its own end.
    let mut top = call.context_top();
    let mut ends: Vec<u32> = call
        .context_breaks(decodes, prefill)
        .into_iter()
        .filter(|&end| end > 1 && end < top)
        .collect();
    ends.sort_unstable();
    if let Some((segment_start, end, _)) = ragged_segment(call) {
        ends.push(segment_start);
        top = end;
    }
    ends.push(top);
    let mut reached = None;
    for end in ends {
        let reaches = if end == top {
            model(f64::from(end)) > target
        } else {
            model(f64::from(end)) >= target
        };
        let end = f64::from(end);
        if reaches {
            reached = Some(end);
            break;
        }
        lo = end;
    }
    let Some(mut hi) = reached else {
        return f64::from(top);
    };
    for _ in 0..BISECTION_STEPS {
        let mid = 0.5 * (lo + hi);
        if model(mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// The full-causal context axis: 1, then contexts doubling from 512 keys up to
/// `doubling_end` and growing 4x past it, each half a tile past the boundary,
/// capped by `top`.
pub(crate) fn global_context_axis(max_model_len: u32, doubling_end: u32, top: u32) -> Vec<u32> {
    let boundaries = std::iter::successors(Some(512_u32), |&keys| {
        let step = if keys < doubling_end { 2 } else { 4 };
        keys.checked_mul(step)
    });
    let mut values: Vec<u32> = std::iter::once(1)
        .chain(boundaries.map(|keys| keys + CONTEXT_TILE_OFFSET))
        .take_while(|&context| context < max_model_len)
        .collect();
    values.retain(|&context| context < top);
    values.push(top);
    values
}
