//! SGLang's prefill delayer, a lifecycle gate on fresh-prompt admission of a
//! multi-rank (attention DP) chunked-prefill lifecycle.
//!
//! SGLang (`srt/managers/prefill_delayer.py`) negotiates once per scheduler
//! pass across every DP rank whether this pass may admit new prompts. Each
//! rank reports whether it could prefill now, its token usage, its running
//! batch, the largest recent prefill batch it attempted and its waiting
//! queue; every rank then applies the same verdict. Delaying a prefill that
//! only some ranks can run keeps the ranks' iterations aligned (a DP
//! attention iteration is lockstep, so one rank's prefill makes every other
//! rank wait), and delaying while the ranks' decode batches have fewer free
//! slots than a typical prefill batch lets decodes finish first.
//!
//! Mapping onto the simulator (one rank = one attention DP partition, one pass
//! = one `form_batch`):
//!
//! - `prefillable` is true only for a partition that will get prefill tokens
//!   on this pass: a started prompt whose next chunk is non-empty within the
//!   budget (its chunk runs whatever the verdict, as SGLang's mid-chunk rank
//!   reports `True` and ignores the result), or a fresh head the admission
//!   pass would admit now, judged by a read-only probe through the
//!   admission's own chunk, footprint and fit checks. A landed tier read is
//!   judged with its read hold released, as admission puts it back first, so
//!   its whole footprint must fit; a head that is only pending behind a tier
//!   read, or still loading, does not count however soon its read could
//!   start.
//! - A rank whose queue head admission would refuse only for KV (a landed
//!   read or a fresh head whose whole footprint does not fit) is `neutral`:
//!   it takes no part in the all/mixed status, which reads the other ranks
//!   only (all: every non-neutral rank is prefillable). Waiting for KV to
//!   free gains nothing a delay could buy, whereas a pending read, a
//!   scattering session or a started chunk with no budget is soon ready
//!   and still makes the pass `mixed`. Not SGLang (its ranks report a
//!   KV-blocked head as not prefillable).
//! - The verdict gates only fresh admission (`FreshAdmissionStep.admits`) and
//!   staged tier-read starts; started chunks and decodes run regardless.
//! - Every pass that reaches formation negotiates; a pass whose verdict
//!   denies and that runs nothing still counts. Idle delayed passes are one
//!   shell wakeup apart: the next simulator tick (`tick_dt_us`), or
//!   `idle_pass` when it is positive (a sim-only knob, not SGLang).
//! - `max_delay` is simulated time, where SGLang reads `time.perf_counter()`.
//! - The tracker observes prefill requests only (the started chunks and fresh
//!   prompts scheduled on the partition), under every batch policy; SGLang's
//!   mixed-chunk batch size, which also counts merged decodes, is not copied.
//!
//! [`negotiate`] is the pure verdict (SGLang's
//! `_negotiate_should_allow_prefill_pure`); [`PrefillDelayer`] owns its state
//! across passes, the per-rank trackers, counters, and the optional log.

use std::collections::{HashMap, VecDeque};

use crate::common::{RequestId, Time};
use crate::log::{
    PrefillDelayerLogger, PrefillDelayerPassEntry, PrefillDelayerRankEntry,
    PrefillDelayerRequestEntry,
};

/// The delayer's options, as SGLang's server arguments name them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrefillDelayerConfig {
    /// `prefill_delayer_max_delay_passes`: at most `max_delay_passes - 1`
    /// consecutive delayed passes.
    pub max_delay_passes: u32,
    /// `prefill_delayer_token_usage_low_watermark`: a prefillable rank whose
    /// token usage is below this releases the pass.
    pub token_usage_low_watermark: Option<f64>,
    /// `prefill_delayer_queue_min_ratio`: opt-in queue trigger.
    pub queue_min_ratio: Option<f64>,
    /// `prefill_delayer_max_delay_ms` (default 5000 ms): the queue trigger's
    /// cap on one wait, in simulated time.
    pub max_delay: Time,
    /// `SGLANG_PREFILL_DELAYER_MAX_PREFILL_BS_WINDOW_SIZE`: attempts each
    /// rank's tracker keeps.
    pub bs_window: u32,
    /// Sim-only: the time between two delayed passes that ran nothing;
    /// `Time::ZERO` is the next simulator tick.
    pub idle_pass: Time,
    /// `max_running_requests` per rank; `None` derives it at build
    /// (speculative: `max_batch_tokens / (verify width + drafting slots)`).
    pub max_running_requests: Option<u32>,
}

/// `prefill_max_requests`, which the queue trigger also reads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct NegotiateParams {
    pub(crate) max_delay_passes: u32,
    pub(crate) token_usage_low_watermark: Option<f64>,
    pub(crate) queue_min_ratio: Option<f64>,
    pub(crate) max_delay: Time,
    /// Per rank (DP attention).
    pub(crate) max_running_requests: u32,
    pub(crate) prefill_max_requests: Option<u32>,
}

/// One rank's report for a pass (SGLang's all-gathered row).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct RankFacts {
    pub(crate) prefillable: bool,
    /// Its head is refused only for KV: out of the all/mixed status.
    pub(crate) neutral: bool,
    pub(crate) token_usage: f64,
    pub(crate) running: u32,
    pub(crate) max_prefill_bs: u32,
    pub(crate) waiting: u32,
}

/// How many ranks could prefill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Prefillable {
    All,
    None,
    Mixed,
}

impl Prefillable {
    fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::None => "none",
            Self::Mixed => "mixed",
        }
    }
}

/// SGLang's `output_reason`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum DelayReason {
    /// A prefillable rank's token usage is under the low watermark.
    TokenWatermark,
    Delay,
    WaitTimeout,
    WaitSuccess,
    NoWait,
    /// No rank could prefill (SGLang's empty reason).
    NoPrefill,
}

impl DelayReason {
    const ALL: [Self; 6] = [
        Self::TokenWatermark,
        Self::Delay,
        Self::WaitTimeout,
        Self::WaitSuccess,
        Self::NoWait,
        Self::NoPrefill,
    ];

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::TokenWatermark => "token_watermark",
            Self::Delay => "delay",
            Self::WaitTimeout => "wait_timeout",
            Self::WaitSuccess => "wait_success",
            Self::NoWait => "no_wait",
            Self::NoPrefill => "",
        }
    }

    fn index(self) -> usize {
        Self::ALL.iter().position(|&reason| reason == self).unwrap()
    }
}

/// A wait in progress (SGLang's `_State`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WaitState {
    pub(crate) delayed_count: u32,
    pub(crate) start: Time,
}

/// One pass's verdict.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Negotiation {
    pub(crate) next: Option<WaitState>,
    /// Whether the skip-first exemption was spent on this pass.
    pub(crate) skip_first_spent: bool,
    pub(crate) status: Prefillable,
    pub(crate) allow: bool,
    pub(crate) reason: DelayReason,
    pub(crate) num_prefillable: u32,
    /// Ranks out of the all/mixed status ([`RankFacts::neutral`]).
    pub(crate) num_neutral: u32,
    pub(crate) num_watermark: u32,
    /// The released wait's passes and time; zero on a delaying pass.
    pub(crate) wait_passes: u32,
    pub(crate) wait: Time,
    /// The largest `max_prefill_bs` over the ranks.
    pub(crate) max_prefill_bs_max: u32,
}

/// SGLang's `_negotiate_should_allow_prefill_pure` over every rank's facts.
/// `skip_first`: the once-per-lifetime exemption of the first slot/queue
/// trigger is still unspent.
pub(crate) fn negotiate(
    prev: Option<WaitState>,
    skip_first: bool,
    facts: &[RankFacts],
    params: &NegotiateParams,
    now: Time,
) -> Negotiation {
    let watermark = |rank: &RankFacts| {
        rank.prefillable
            && params
                .token_usage_low_watermark
                .is_some_and(|low| rank.token_usage < low)
    };
    let num_prefillable = facts.iter().filter(|rank| rank.prefillable).count() as u32;
    let num_neutral = facts
        .iter()
        .filter(|rank| rank.neutral && !rank.prefillable)
        .count() as u32;
    let num_watermark = facts.iter().filter(|rank| watermark(rank)).count() as u32;
    let status = if num_prefillable == 0 {
        Prefillable::None
    } else if (num_prefillable + num_neutral) as usize == facts.len() {
        Prefillable::All
    } else {
        Prefillable::Mixed
    };
    let max_prefill_bs_max = facts
        .iter()
        .map(|rank| rank.max_prefill_bs)
        .max()
        .unwrap_or(0);
    let waited = |prev: Option<WaitState>| {
        prev.map_or(Time::ZERO, |state| {
            Time::from_ns(now.as_ns().saturating_sub(state.start.as_ns()))
        })
    };
    let base = Negotiation {
        next: None,
        skip_first_spent: false,
        status,
        allow: true,
        reason: DelayReason::NoPrefill,
        num_prefillable,
        num_neutral,
        num_watermark,
        wait_passes: prev.map_or(0, |state| state.delayed_count),
        wait: waited(prev),
        max_prefill_bs_max,
    };
    let release = |reason| Negotiation { reason, ..base };
    let delay_or_timeout = || {
        let delayed = prev.map_or(0, |state| state.delayed_count);
        if delayed + 1 < params.max_delay_passes {
            let state = prev.unwrap_or(WaitState {
                delayed_count: 0,
                start: now,
            });
            Negotiation {
                next: Some(WaitState {
                    delayed_count: state.delayed_count + 1,
                    ..state
                }),
                allow: false,
                reason: DelayReason::Delay,
                wait_passes: 0,
                wait: Time::ZERO,
                ..base
            }
        } else {
            release(DelayReason::WaitTimeout)
        }
    };
    match status {
        Prefillable::None => release(DelayReason::NoPrefill),
        Prefillable::Mixed if num_watermark > 0 => release(DelayReason::TokenWatermark),
        Prefillable::Mixed => delay_or_timeout(),
        Prefillable::All if num_watermark > 0 => release(DelayReason::TokenWatermark),
        Prefillable::All => {
            let running_max = facts.iter().map(|rank| rank.running).max().unwrap_or(0);
            let waiting_max = facts.iter().map(|rank| rank.waiting).max().unwrap_or(0);
            let mut queue_condition = false;
            if let Some(ratio) = params.queue_min_ratio.filter(|_| running_max > 0) {
                let capacity = params.prefill_max_requests.unwrap_or(max_prefill_bs_max);
                let queue_min = ((f64::from(running_max) * ratio) as u32).min(capacity);
                queue_condition = queue_min > 0 && waiting_max < queue_min;
                if queue_condition && prev.is_some() && waited(prev) >= params.max_delay {
                    queue_condition = false;
                }
            }
            let slot_condition = i64::from(params.max_running_requests) - i64::from(running_max)
                < i64::from(max_prefill_bs_max);
            if slot_condition || queue_condition {
                if skip_first {
                    let reason = if prev.is_some() {
                        DelayReason::WaitSuccess
                    } else {
                        DelayReason::NoWait
                    };
                    return Negotiation {
                        skip_first_spent: true,
                        ..release(reason)
                    };
                }
                return delay_or_timeout();
            }
            release(if prev.is_some() {
                DelayReason::WaitSuccess
            } else {
                DelayReason::NoWait
            })
        }
    }
}

/// SGLang's `RecentPrefillBatchSizeTracker`: the largest of the latest
/// non-empty prefill attempts.
#[derive(Clone, Debug)]
struct RecentPrefillBatchSizes {
    window: usize,
    attempts: VecDeque<u32>,
}

impl RecentPrefillBatchSizes {
    fn new(window: u32) -> Self {
        assert!(window > 0, "prefill delayer bs window must be positive");
        Self {
            window: window as usize,
            attempts: VecDeque::with_capacity(window as usize),
        }
    }

    fn max(&self) -> u32 {
        self.attempts.iter().copied().max().unwrap_or(0)
    }

    fn observe(&mut self, attempted: u32) {
        debug_assert!(attempted > 0);
        if self.attempts.len() == self.window {
            self.attempts.pop_front();
        }
        self.attempts.push_back(attempted);
    }
}

/// What one rank did on a pass, for its tracker.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RankOutcome {
    /// Prefill requests the pass scheduled on the rank.
    pub(crate) prefill_requests: u32,
    /// Prefill tokens the pass scheduled on the rank (the per-rank log only).
    pub(crate) prefill_tokens: u32,
    /// What the admission pass saw on the rank (the per-rank log only).
    pub(crate) diag: RankDiag,
}

/// Why a rank reported prefillable: the check of the facts probe that passed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrefillableWhy {
    /// It has a started prompt.
    Started,
    /// Its fresh head's tier read has landed and its whole footprint fits
    /// once the read hold is released.
    Landed,
    /// Its fresh head's context is in HBM and its first chunk and KV fit.
    FreshFits,
}

impl PrefillableWhy {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Started => "started",
            Self::Landed => "landed",
            Self::FreshFits => "fresh_fits",
        }
    }
}

/// Why the facts probe found a rank not prefillable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Unprefillable {
    /// No started prompt exists and the fresh head passes every admission
    /// check but KV: the rank is neutral in the all/mixed status.
    KvBlocked,
    /// Anything else: nothing waiting, a gated step, a started chunk with no
    /// budget, a head pending behind a tier read or a scattering session, no
    /// decode slot, or an empty first chunk.
    NotReady,
}

/// Where a rank's last fresh-admission pass of a formation stopped: the
/// check of `admit_fresh_prompts` that ended its loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FreshStop {
    /// The step admits nothing (a denied verdict or a retracting step).
    Gated,
    /// The budget left is at most the drafting slots.
    Budget,
    /// `prefill_max_requests` or the gate's prompt cap.
    MaxPrompts,
    /// No candidate left in the queues the pass reads.
    QueueEmpty,
    /// The head needs a tier read that cannot start (its hold does not fit,
    /// or the read-wait bound blocks).
    ReadBlocked,
    /// No future verify-window slot for a decoding prompt.
    DecodeSlots,
    /// The started order's gate refuses the head (longer than a started
    /// prompt, or ranked out).
    OrderGate,
    /// The head's first chunk is empty within the budget, or the pad rule.
    ChunkZero,
    /// The head's KV footprint does not fit.
    KvFit,
}

impl FreshStop {
    fn as_str(self) -> &'static str {
        match self {
            Self::Gated => "gated",
            Self::Budget => "budget",
            Self::MaxPrompts => "max_prompts",
            Self::QueueEmpty => "queue_empty",
            Self::ReadBlocked => "read_blocked",
            Self::DecodeSlots => "decode_slots",
            Self::OrderGate => "order_gate",
            Self::ChunkZero => "chunk_zero",
            Self::KvFit => "kv_fit",
        }
    }
}

/// One rank's admission diagnostics for a formation (the per-rank log only;
/// nothing reads it back into a decision).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RankDiag {
    /// The facts probe's reason; `None`: not prefillable.
    pub(crate) why: Option<PrefillableWhy>,
    /// Not prefillable only for KV: neutral in the status.
    pub(crate) kv_blocked: bool,
    /// Started prompts at the start of the fill.
    pub(crate) started: u32,
    /// Started prompts whose chunk could not run this formation.
    pub(crate) started_unscheduled: u32,
    /// Prefill budget the fill began with.
    pub(crate) budget: u32,
    /// Fresh-admission passes run on the rank.
    pub(crate) fresh_passes: u32,
    /// Where the last fresh-admission pass stopped.
    pub(crate) fresh_stop: Option<FreshStop>,
    /// Tier reads started (staged loading pass or at the head).
    pub(crate) reads_started: u32,
    /// Heads passed over holding nothing (staged and not landed, past the
    /// read-wait bound, or their session still scattering).
    pub(crate) passed_over: u32,
    /// Fresh prompts admitted.
    pub(crate) admitted: u32,
    /// Queued requests (pending plus landed reads) at the facts probe.
    pub(crate) waiting: u32,
    /// Tier reads in flight on the rank after the fill.
    pub(crate) reading: u32,
    /// Live decodes at the facts probe.
    pub(crate) running: u32,
}

/// Why a prefillable rank got no prefill token on a pass, from the
/// admission path it took (see [`RankDiag`]); `""` when it got some or was
/// not prefillable.
pub(crate) fn zero_token_reason(diag: &RankDiag, allow: bool, prefill_tokens: u32) -> &'static str {
    if prefill_tokens == 0 && diag.kv_blocked {
        return "kv_blocked";
    }
    if prefill_tokens > 0 || diag.why.is_none() {
        return "";
    }
    if diag.started > 0 && diag.started_unscheduled > 0 {
        return "started_unscheduled";
    }
    if !allow {
        return "delayed";
    }
    match diag.fresh_stop {
        None if diag.started > 0 => "started_other",
        None => "no_fresh_pass",
        Some(FreshStop::Gated) => "retracted",
        Some(FreshStop::QueueEmpty) if diag.reads_started > 0 => "tier_read_started",
        Some(FreshStop::QueueEmpty) if diag.passed_over > 0 => "tier_read_not_landed",
        Some(stop) => stop.as_str(),
    }
}

/// The delayer a lifecycle owns across passes.
pub(crate) struct PrefillDelayer {
    config: PrefillDelayerConfig,
    params: NegotiateParams,
    state: Option<WaitState>,
    skip_first: bool,
    trackers: Vec<RecentPrefillBatchSizes>,
    /// This pass's facts and verdict, between [`Self::negotiate`] and
    /// [`Self::finish_pass`].
    facts: Vec<RankFacts>,
    verdict: Option<Negotiation>,
    /// Passes negotiated so far.
    passes: u64,
    /// Denied passes so far; a request's delay is the difference between its
    /// admission and its enqueue.
    denied_passes: u64,
    queued_at: HashMap<RequestId, u64>,
    /// Earliest next pass after a delayed pass that ran nothing.
    idle_until: Option<Time>,
    counts: [u64; 6],
    worker: u16,
    logger: Option<PrefillDelayerLogger>,
}

impl PrefillDelayer {
    pub(crate) fn new(
        config: PrefillDelayerConfig,
        max_running_requests: u32,
        prefill_max_requests: Option<u32>,
        partitions: usize,
        worker: u16,
        logger: Option<PrefillDelayerLogger>,
    ) -> Self {
        assert!(
            config.max_delay_passes > 0,
            "prefill delayer max_delay_passes must be positive"
        );
        assert!(
            max_running_requests > 0,
            "prefill delayer max_running_requests must be positive"
        );
        Self {
            params: NegotiateParams {
                max_delay_passes: config.max_delay_passes,
                token_usage_low_watermark: config.token_usage_low_watermark,
                queue_min_ratio: config.queue_min_ratio,
                max_delay: config.max_delay,
                max_running_requests,
                prefill_max_requests,
            },
            config,
            state: None,
            skip_first: true,
            trackers: (0..partitions)
                .map(|_| RecentPrefillBatchSizes::new(config.bs_window))
                .collect(),
            facts: Vec::with_capacity(partitions),
            verdict: None,
            passes: 0,
            denied_passes: 0,
            queued_at: HashMap::new(),
            idle_until: None,
            counts: [0; 6],
            worker,
            logger,
        }
    }

    /// Whether the passes are logged (the per-rank diagnostics are gathered
    /// only then).
    pub(crate) fn logs(&self) -> bool {
        self.logger.is_some()
    }

    /// `partition`'s largest recent prefill attempt.
    pub(crate) fn max_prefill_bs(&self, partition: usize) -> u32 {
        self.trackers[partition].max()
    }

    /// No pass before this time: the last pass was delayed and ran nothing.
    pub(crate) fn idle_until(&self) -> Option<Time> {
        self.idle_until
    }

    /// A request entered (or re-entered) its rank's queue.
    pub(crate) fn on_queued(&mut self, request: RequestId) {
        self.queued_at.insert(request, self.denied_passes);
    }

    /// A queued request was admitted on `partition` at `now`; logs the
    /// passes it waited through denied.
    pub(crate) fn on_admitted(&mut self, request: RequestId, partition: u16, now: Time) {
        let Some(queued_at) = self.queued_at.remove(&request) else {
            return;
        };
        if let Some(logger) = self.logger.as_mut() {
            logger.record_request(PrefillDelayerRequestEntry {
                worker_id: self.worker,
                partition_id: partition,
                request_id: request.0,
                time_ms: now.as_ms(),
                prefill_delay_passes: self.denied_passes - queued_at,
            });
        }
    }

    /// A queued request was cancelled.
    pub(crate) fn on_cancelled(&mut self, request: RequestId) {
        self.queued_at.remove(&request);
    }

    /// Negotiate this pass over `facts` (one per rank, in rank order).
    pub(crate) fn negotiate(&mut self, facts: Vec<RankFacts>, now: Time) -> bool {
        let verdict = negotiate(self.state, self.skip_first, &facts, &self.params, now);
        self.state = verdict.next;
        if verdict.skip_first_spent {
            self.skip_first = false;
        }
        self.passes += 1;
        if !verdict.allow {
            self.denied_passes += 1;
        }
        self.counts[verdict.reason.index()] += 1;
        self.facts = facts;
        self.verdict = Some(verdict);
        verdict.allow
    }

    /// The pass formed: observe each rank's prefill attempt (SGLang's
    /// `finalize`), log it, and space the next pass if it ran nothing.
    pub(crate) fn finish_pass(
        &mut self,
        outcomes: &[RankOutcome],
        runs: bool,
        iteration: u64,
        now: Time,
    ) {
        let verdict = self.verdict.take().expect("finish_pass follows negotiate");
        let mut actual_execution = false;
        for (partition, (outcome, facts)) in outcomes.iter().zip(&self.facts).enumerate() {
            actual_execution |= outcome.prefill_requests > 0;
            let observed = if outcome.prefill_requests > 0 {
                outcome.prefill_requests
            } else if facts.prefillable {
                // SGLang's attempted estimate of a pass that admitted nothing.
                facts.waiting.max(1).min(
                    self.params
                        .max_running_requests
                        .saturating_sub(facts.running)
                        .max(1),
                )
            } else {
                0
            };
            if observed > 0 {
                self.trackers[partition].observe(observed);
            }
        }
        self.idle_until = (!verdict.allow && !runs && self.config.idle_pass > Time::ZERO)
            .then(|| now + self.config.idle_pass);
        if let Some(logger) = self.logger.as_mut() {
            logger.record_pass(PrefillDelayerPassEntry {
                worker_id: self.worker,
                pass: self.passes,
                iteration,
                time_ms: now.as_ms(),
                status: verdict.status.as_str(),
                allow: verdict.allow,
                reason: verdict.reason.as_str(),
                num_prefillable: verdict.num_prefillable,
                num_neutral: verdict.num_neutral,
                num_watermark: verdict.num_watermark,
                wait_passes: verdict.wait_passes,
                wait_ms: verdict.wait.as_ms(),
                actual_execution,
                max_prefill_bs_max: verdict.max_prefill_bs_max,
            });
            for (partition, (outcome, facts)) in outcomes.iter().zip(&self.facts).enumerate() {
                let diag = &outcome.diag;
                logger.record_rank(PrefillDelayerRankEntry {
                    worker_id: self.worker,
                    pass: self.passes,
                    iteration,
                    time_ms: now.as_ms(),
                    partition_id: partition as u16,
                    allow: verdict.allow,
                    prefillable: facts.prefillable,
                    why: match diag.why {
                        Some(why) => why.as_str(),
                        None if diag.kv_blocked => "kv_blocked",
                        None => "",
                    },
                    prefill_tokens: outcome.prefill_tokens,
                    prefill_requests: outcome.prefill_requests,
                    zero_reason: zero_token_reason(diag, verdict.allow, outcome.prefill_tokens),
                    fresh_stop: diag.fresh_stop.map_or("", FreshStop::as_str),
                    fresh_passes: diag.fresh_passes,
                    started: diag.started,
                    started_unscheduled: diag.started_unscheduled,
                    budget: diag.budget,
                    reads_started: diag.reads_started,
                    passed_over: diag.passed_over,
                    admitted: diag.admitted,
                    waiting: diag.waiting,
                    reading: diag.reading,
                    running: diag.running,
                    token_usage: facts.token_usage,
                });
            }
        }
    }
}

impl Drop for PrefillDelayer {
    fn drop(&mut self) {
        let counts: Vec<String> = DelayReason::ALL
            .iter()
            .map(|reason| {
                let name = match reason.as_str() {
                    "" => "no_prefill",
                    name => name,
                };
                format!("{name}={}", self.counts[reason.index()])
            })
            .collect();
        tracing::info!(
            worker = self.worker,
            passes = self.passes,
            denied = self.denied_passes,
            "prefill delayer reasons: {}",
            counts.join(" ")
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params() -> NegotiateParams {
        NegotiateParams {
            max_delay_passes: 30,
            token_usage_low_watermark: None,
            queue_min_ratio: None,
            max_delay: Time::from_ms(5000.0),
            max_running_requests: 64,
            prefill_max_requests: None,
        }
    }

    fn rank(prefillable: bool) -> RankFacts {
        RankFacts {
            prefillable,
            neutral: false,
            token_usage: 0.9,
            running: 0,
            max_prefill_bs: 0,
            waiting: 4,
        }
    }

    /// A pass on which every rank is prefillable and decode leaves fewer free
    /// slots than a recent prefill batch.
    fn saturated() -> Vec<RankFacts> {
        vec![
            RankFacts {
                running: 60,
                max_prefill_bs: 8,
                ..rank(true)
            };
            2
        ]
    }

    const T0: Time = Time::ZERO;

    fn outcome(prefill_requests: u32) -> RankOutcome {
        RankOutcome {
            prefill_requests,
            prefill_tokens: 0,
            diag: RankDiag::default(),
        }
    }

    #[test]
    fn a_kv_blocked_rank_is_neutral_but_a_rank_not_ready_makes_the_pass_mixed() {
        let p = params();
        let blocked = RankFacts {
            neutral: true,
            ..rank(false)
        };
        let all = negotiate(None, false, &[rank(true), blocked], &p, T0);
        assert_eq!(
            (all.status, all.allow, all.num_neutral),
            (Prefillable::All, true, 1)
        );
        // A rank whose read is still landing is not neutral: the pass waits.
        let mixed = negotiate(None, false, &[rank(true), blocked, rank(false)], &p, T0);
        assert_eq!((mixed.status, mixed.allow), (Prefillable::Mixed, false));
        let none = negotiate(None, false, &[blocked, blocked], &p, T0);
        assert_eq!(
            (none.status, none.allow, none.reason),
            (Prefillable::None, true, DelayReason::NoPrefill)
        );
    }

    #[test]
    fn a_zero_token_reason_follows_the_admission_path() {
        let fresh = RankDiag {
            why: Some(PrefillableWhy::Landed),
            fresh_passes: 1,
            fresh_stop: Some(FreshStop::QueueEmpty),
            reads_started: 1,
            ..RankDiag::default()
        };
        assert_eq!(zero_token_reason(&fresh, true, 0), "tier_read_started");
        assert_eq!(zero_token_reason(&fresh, true, 512), "");
        assert_eq!(zero_token_reason(&fresh, false, 0), "delayed");
        let pending = RankDiag {
            reads_started: 0,
            passed_over: 2,
            ..fresh
        };
        assert_eq!(zero_token_reason(&pending, true, 0), "tier_read_not_landed");
        let kv = RankDiag {
            fresh_stop: Some(FreshStop::KvFit),
            ..fresh
        };
        assert_eq!(zero_token_reason(&kv, true, 0), "kv_fit");
        let started = RankDiag {
            why: Some(PrefillableWhy::Started),
            started: 1,
            started_unscheduled: 1,
            ..RankDiag::default()
        };
        // A started chunk runs whatever the verdict.
        assert_eq!(zero_token_reason(&started, false, 0), "started_unscheduled");
        assert_eq!(zero_token_reason(&RankDiag::default(), true, 0), "");
        let blocked = RankDiag {
            kv_blocked: true,
            ..RankDiag::default()
        };
        assert_eq!(zero_token_reason(&blocked, true, 0), "kv_blocked");
    }

    #[test]
    fn prefillable_status_is_all_none_or_mixed() {
        let p = params();
        let all = negotiate(None, false, &[rank(true), rank(true)], &p, T0);
        assert_eq!(
            (all.status, all.allow, all.reason),
            (Prefillable::All, true, DelayReason::NoWait)
        );
        let none = negotiate(None, false, &[rank(false), rank(false)], &p, T0);
        assert_eq!(
            (none.status, none.allow, none.reason),
            (Prefillable::None, true, DelayReason::NoPrefill)
        );
        let mixed = negotiate(None, false, &[rank(true), rank(false)], &p, T0);
        assert_eq!(
            (mixed.status, mixed.allow, mixed.reason),
            (Prefillable::Mixed, false, DelayReason::Delay)
        );
        assert_eq!(
            mixed.next,
            Some(WaitState {
                delayed_count: 1,
                start: T0
            })
        );
    }

    #[test]
    fn a_low_watermark_rank_releases_before_the_slot_trigger() {
        let mut p = params();
        p.token_usage_low_watermark = Some(0.5);
        let mut facts = saturated();
        facts[1].token_usage = 0.2;
        let out = negotiate(None, false, &facts, &p, T0);
        assert_eq!(
            (out.allow, out.reason, out.num_watermark),
            (true, DelayReason::TokenWatermark, 1)
        );
        // A low-usage rank that cannot prefill does not count.
        let mut mixed = vec![rank(true), rank(false)];
        mixed[1].token_usage = 0.1;
        assert_eq!(
            negotiate(None, false, &mixed, &p, T0).reason,
            DelayReason::Delay
        );
    }

    #[test]
    fn skip_first_releases_the_first_trigger_once() {
        let p = params();
        let out = negotiate(None, true, &saturated(), &p, T0);
        assert!(out.allow && out.skip_first_spent);
        assert_eq!((out.reason, out.next), (DelayReason::NoWait, None));
        let out = negotiate(None, false, &saturated(), &p, T0);
        assert!(!out.allow && !out.skip_first_spent);
    }

    #[test]
    fn the_slot_trigger_delays_29_passes_then_times_out() {
        let p = params();
        let mut state = None;
        for pass in 1..=29 {
            let out = negotiate(state, false, &saturated(), &p, Time::from_ms(pass as f64));
            assert!(!out.allow, "pass {pass}");
            state = out.next;
            assert_eq!(state.unwrap().delayed_count, pass);
            assert_eq!(state.unwrap().start, Time::from_ms(1.0));
        }
        let out = negotiate(state, false, &saturated(), &p, Time::from_ms(30.0));
        assert_eq!(
            (out.allow, out.reason, out.next),
            (true, DelayReason::WaitTimeout, None)
        );
        assert_eq!((out.wait_passes, out.wait), (29, Time::from_ms(29.0)));
    }

    #[test]
    fn a_released_wait_reports_success() {
        let p = params();
        let waiting = Some(WaitState {
            delayed_count: 3,
            start: T0,
        });
        let out = negotiate(
            waiting,
            false,
            &[rank(true), rank(true)],
            &p,
            Time::from_ms(2.0),
        );
        assert_eq!(
            (out.allow, out.reason, out.wait_passes),
            (true, DelayReason::WaitSuccess, 3)
        );
    }

    #[test]
    fn mixed_status_times_out_after_max_delay_passes() {
        let p = params();
        let state = Some(WaitState {
            delayed_count: 29,
            start: T0,
        });
        let out = negotiate(state, false, &[rank(true), rank(false)], &p, T0);
        assert_eq!((out.allow, out.reason), (true, DelayReason::WaitTimeout));
    }

    #[test]
    fn no_prefillable_rank_resets_the_streak() {
        let p = params();
        let state = Some(WaitState {
            delayed_count: 5,
            start: T0,
        });
        let out = negotiate(state, false, &[rank(false), rank(false)], &p, T0);
        assert_eq!((out.allow, out.next), (true, None));
    }

    #[test]
    fn the_queue_trigger_waits_for_a_queue_then_releases_on_sim_time() {
        let mut p = params();
        p.queue_min_ratio = Some(0.5);
        p.max_running_requests = 1000; // the slot trigger stays off
        let facts = vec![
            RankFacts {
                running: 20,
                max_prefill_bs: 8,
                waiting: 2,
                ..rank(true)
            };
            2
        ];
        // queue_min = min(20 * 0.5, 8) = 8 > 2 waiting.
        let out = negotiate(None, false, &facts, &p, T0);
        assert_eq!((out.allow, out.reason), (false, DelayReason::Delay));
        let out = negotiate(out.next, false, &facts, &p, Time::from_ms(4999.0));
        assert!(!out.allow);
        let out = negotiate(out.next, false, &facts, &p, Time::from_ms(5000.0));
        assert_eq!((out.allow, out.reason), (true, DelayReason::WaitSuccess));
        // prefill_max_requests caps queue_min.
        p.prefill_max_requests = Some(2);
        assert!(negotiate(None, false, &facts, &p, T0).allow);
    }

    #[test]
    fn the_tracker_keeps_the_window_maximum() {
        let mut tracker = RecentPrefillBatchSizes::new(3);
        assert_eq!(tracker.max(), 0);
        for size in [9, 1, 2] {
            tracker.observe(size);
        }
        assert_eq!(tracker.max(), 9);
        tracker.observe(3);
        assert_eq!(tracker.max(), 3);
    }

    #[test]
    fn denied_and_idle_passes_update_the_trackers_as_sglang_finalizes() {
        let config = PrefillDelayerConfig {
            max_delay_passes: 30,
            token_usage_low_watermark: None,
            queue_min_ratio: None,
            max_delay: Time::from_ms(5000.0),
            bs_window: 16,
            idle_pass: Time::from_ms(1.0),
            max_running_requests: Some(10),
        };
        let mut delayer = PrefillDelayer::new(config, 10, None, 2, 0, None);
        let facts = vec![
            RankFacts {
                running: 8,
                waiting: 5,
                ..rank(true)
            },
            rank(false),
        ];
        assert!(!delayer.negotiate(facts, T0));
        let idle = [outcome(0); 2];
        delayer.finish_pass(&idle, false, 0, T0);
        // Denied, prefillable: min(max(5, 1), max(10 - 8, 1)) = 2; idle rank: nothing.
        assert_eq!(
            (delayer.max_prefill_bs(0), delayer.max_prefill_bs(1)),
            (2, 0)
        );
        assert_eq!(delayer.idle_until(), Some(Time::from_ms(1.0)));
        // Actual prefill admits win over the estimate.
        delayer.negotiate(vec![rank(true), rank(true)], Time::from_ms(1.0));
        delayer.finish_pass(&[outcome(4), outcome(1)], true, 1, Time::from_ms(1.0));
        assert_eq!(
            (delayer.max_prefill_bs(0), delayer.max_prefill_bs(1)),
            (4, 1)
        );
        assert_eq!(delayer.idle_until(), None);
    }

    #[test]
    fn a_request_counts_the_denied_passes_it_waited() {
        let config = PrefillDelayerConfig {
            max_delay_passes: 30,
            token_usage_low_watermark: None,
            queue_min_ratio: None,
            max_delay: Time::from_ms(5000.0),
            bs_window: 16,
            idle_pass: Time::ZERO,
            max_running_requests: None,
        };
        let mut delayer = PrefillDelayer::new(config, 10, None, 2, 0, None);
        delayer.on_queued(RequestId(1));
        for _ in 0..3 {
            delayer.negotiate(vec![rank(true), rank(false)], T0);
            delayer.finish_pass(&[outcome(0); 2], false, 0, T0);
        }
        assert_eq!(delayer.denied_passes - delayer.queued_at[&RequestId(1)], 3);
        assert_eq!(delayer.idle_until(), None);
    }
}
