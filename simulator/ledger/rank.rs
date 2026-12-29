//! One rank's KV memory, and what a reservation rule may read of it.

use std::cell::Cell;

use common::{IdMap, RequestId};

use crate::draft::RankDraft;
use crate::kv_accounting::KvAccounting;
use crate::prefix::PrefixCache;
use crate::request::{Phase, Request};

#[derive(Clone, Debug)]
pub(crate) struct RankState {
    /// Unordered; an order sorts it.
    pub(crate) waiting: Vec<RequestId>,
    /// In start order.
    pub(crate) started: Vec<RequestId>,
    /// In the order they entered decode.
    pub(crate) decoding: Vec<RequestId>,
    /// Units decoding requests hold.
    pub(crate) resident: u64,
    /// Units set aside for started prompts.
    pub(crate) promised: u64,
    /// Units of resume points decoding requests passed. They yield to
    /// everything but retained prefixes.
    pub(crate) checkpoints: u64,
    pub(crate) cache: PrefixCache,
    /// [`RankView::peak_units`] of the decoding set; cleared when it changes.
    pub(crate) peak: Cell<Option<u64>>,
}

impl RankState {
    pub(crate) fn new(cache: PrefixCache) -> Self {
        Self {
            waiting: Vec::new(),
            started: Vec::new(),
            decoding: Vec::new(),
            resident: 0,
            promised: 0,
            checkpoints: 0,
            cache,
            peak: Cell::new(None),
        }
    }
}

/// How much memory a request must find free to start. The ledger checks what
/// is physically there; the rule decides what to keep clear for the future.
pub trait Reserve {
    /// Units set aside until the prompt is done, for a prompt that ends at
    /// `prompt_end` with at most `output_left` tokens to emit.
    fn start_units(&self, accounting: &KvAccounting, prompt_end: u32, output_left: u32) -> u64;

    /// Units the running requests will grow to, kept clear of everything
    /// else. `0` keeps only what they hold.
    fn kept_for_running(&self, rank: &RankView) -> u64;

    /// Whether a request that sets aside `units` may start on `rank`.
    fn may_start(&self, rank: &RankView, units: u64) -> bool;

    /// Called on every rank after each decision, also an empty one.
    fn decided(&mut self, index: crate::Rank, rank: &RankView);
}

/// A rank with a draft's changes on top.
#[derive(Clone, Copy)]
pub struct RankView<'a> {
    pub(crate) index: crate::Rank,
    pub(crate) accounting: &'a KvAccounting,
    pub(crate) rows_per_rank: u32,
    pub(crate) requests: &'a IdMap<RequestId, Request>,
    pub(crate) state: &'a RankState,
    pub(crate) draft: &'a RankDraft,
}

/// One running request, as a reservation rule sees it.
#[derive(Clone, Copy, Debug)]
pub struct Running {
    pub context: u32,
    pub emitted: u32,
    pub output_left: u32,
    pub units: u64,
}

impl<'a> RankView<'a> {
    pub fn index(&self) -> crate::Rank {
        self.index
    }

    pub fn accounting(&self) -> &'a KvAccounting {
        self.accounting
    }

    /// Rows a rank may compute in one step.
    pub fn rows_per_rank(&self) -> u32 {
        self.rows_per_rank
    }

    pub fn capacity_units(&self) -> u64 {
        self.accounting.capacity_units()
    }

    /// Units running requests hold, without this step's growth.
    pub fn resident_units(&self) -> u64 {
        self.state.resident - self.draft.freed
    }

    pub fn promised_units(&self) -> u64 {
        self.state.promised + self.draft.promised
    }

    /// Units this step's decode rows add.
    pub fn growth_units(&self) -> u64 {
        self.draft.growth
    }

    pub fn decode_rows(&self) -> u32 {
        self.draft.decode_rows
    }

    pub fn retracted(&self) -> usize {
        self.draft.retracted.len()
    }

    /// Whether the rank has no request at all.
    pub fn is_empty(&self) -> bool {
        self.state.waiting.is_empty()
            && self.state.started.is_empty()
            && self.state.decoding.is_empty()
    }

    pub fn waiting(&self) -> usize {
        self.state.waiting.len()
    }

    /// Requests started and neither finished nor retracted.
    pub fn active(&self) -> usize {
        self.state.started.len() + self.draft.starts + self.running().count()
    }

    /// Decoding requests that were not retracted, in the order they entered.
    pub fn running(&self) -> impl Iterator<Item = Running> + 'a {
        let (requests, draft) = (self.requests, self.draft);
        self.state
            .decoding
            .iter()
            .filter(move |id| !draft.retracted.contains(id))
            .map(move |id| {
                let request = &requests[id];
                debug_assert_eq!(request.phase, Phase::Decoding);
                Running {
                    context: request.context,
                    emitted: request.emitted,
                    output_left: request.output_left(),
                    units: request.held,
                }
            })
    }

    /// The most units the running requests will hold at once if each emits
    /// all its output and leaves. Growth only turns down when one leaves, so
    /// the maximum is at one of those moments.
    pub fn peak_units(&self) -> u64 {
        if !self.draft.retracted.is_empty() {
            return self.compute_peak();
        }
        if let Some(peak) = self.state.peak.get() {
            return peak;
        }
        let peak = self.compute_peak();
        self.state.peak.set(Some(peak));
        peak
    }

    fn compute_peak(&self) -> u64 {
        let mut running: Vec<Running> = self.running().collect();
        running.sort_by_key(|request| request.output_left);
        peak_of(&running, self.accounting)
    }
}

/// [`RankView::peak_units`] of `running`, sorted by output left.
///
/// Summing over everyone at every exit is quadratic. But nobody shrinks, so
/// between two exits no moment holds more than all that are there at the first
/// would hold at the last: a stretch that cannot beat the best so far is
/// skipped whole.
fn peak_of(running: &[Running], accounting: &KvAccounting) -> u64 {
    // What `running[first..]` hold when `running[last]` emits its last token.
    let held = |first: usize, last: usize| -> u64 {
        let steps = u64::from(running[last].output_left);
        running[first..]
            .iter()
            .map(|r| r.units + accounting.growth_over(u64::from(r.context), steps))
            .sum()
    };
    let mut peak = running.iter().map(|request| request.units).sum();
    let mut stretches = vec![(0, running.len())];
    while let Some((first, end)) = stretches.pop() {
        if first == end || held(first, end - 1) <= peak {
            continue;
        }
        let middle = first + (end - first) / 2;
        peak = peak.max(held(middle, middle));
        stretches.push((first, middle));
        stretches.push((middle + 1, end));
    }
    peak
}

#[cfg(test)]
mod tests {
    use contract::kv_layout::{EngineOverhead, KvCacheLayout, KvCachePart, KvPrecision};

    use super::*;
    use crate::kv_accounting::KvAccountingOptions;

    #[test]
    fn the_peak_is_the_largest_sum_at_any_exit() {
        let bytes = KvPrecision::FP8_E4M3;
        let plain = KvCacheLayout::new().with_part(KvCachePart::per_token("kv", 3, bytes.clone()));
        let blocks = plain
            .clone()
            .with_part(KvCachePart::sliding_window("window", 7, 40, bytes))
            .with_engine(EngineOverhead {
                block_tokens: Some(64),
                fixed_device_bytes: 0,
            });
        let mut seed = 1_u64;
        let mut below = |limit: u64| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) % limit
        };
        for layout in [plain, blocks] {
            let options = KvAccountingOptions::default();
            let accounting = KvAccounting::resolve(&layout, options, 1 << 30).unwrap();
            for count in 0..200 {
                let mut running: Vec<Running> = (0..count % 40)
                    .map(|_| {
                        let context = 1 + below(500) as u32;
                        Running {
                            context,
                            emitted: 0,
                            output_left: 1 + below(300) as u32,
                            units: accounting.held_while_running(u64::from(context), 1),
                        }
                    })
                    .collect();
                running.sort_by_key(|request| request.output_left);
                let now: u64 = running.iter().map(|r| r.units).sum();
                let every_step = (1..=300).map(|steps| {
                    let there = running.iter().filter(|r| r.output_left >= steps);
                    there
                        .map(|r| accounting.held_while_running(u64::from(r.context + steps), 1))
                        .sum()
                });
                assert_eq!(
                    peak_of(&running, &accounting),
                    every_step.fold(now, u64::max)
                );
            }
        }
    }
}
