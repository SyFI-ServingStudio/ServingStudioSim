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
        let mut staying: u64 = running.iter().map(|request| request.units).sum();
        let mut peak = staying;
        let mut index = 0;
        while index < running.len() {
            let steps = running[index].output_left;
            let growth: u64 = match self.accounting.linear_units_per_token() {
                Some(units) => (running.len() - index) as u64 * u64::from(steps) * units,
                None => running[index..]
                    .iter()
                    .map(|request| {
                        self.accounting
                            .growth_over(u64::from(request.context), u64::from(steps))
                    })
                    .sum(),
            };
            peak = peak.max(staying + growth);
            while index < running.len() && running[index].output_left == steps {
                staying -= running[index].units;
                index += 1;
            }
        }
        peak
    }
}
