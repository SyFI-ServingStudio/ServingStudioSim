//! FIFO CPU work before engine admission for independent text requests.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
use std::sync::Arc;

use anyhow::{bail, Result};
use common::{TextGenerationDefinition, Time};

use super::{cache::CachedTrace, Rows, ScheduledRequest, TraceFrontend};

/// API workers render and tokenize each prompt, including its cached prefix.
/// Requests start in send order. A second worker can finish a short prompt
/// while the first worker is still processing an earlier long prompt.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ServerFrontEnd {
    workers: usize,
    fixed: Time,
    per_prompt_token_ns: f64,
}

impl ServerFrontEnd {
    /// `None` when `workers` is unset (no front end: a request reaches the
    /// engine at its arrival, as before). Costs without a worker count are
    /// refused rather than silently ignored.
    pub fn parse(
        workers: Option<u32>,
        fixed_ms: f64,
        us_per_prompt_token: f64,
    ) -> Result<Option<Self>> {
        for (name, value) in [
            ("frontend_fixed_ms", fixed_ms),
            ("frontend_us_per_prompt_token", us_per_prompt_token),
        ] {
            if !(value.is_finite() && value >= 0.0) {
                bail!("workload.{name} must be finite and >= 0 (got {value})");
            }
        }
        match workers {
            None if fixed_ms != 0.0 || us_per_prompt_token != 0.0 => bail!(
                "workload.frontend_fixed_ms / frontend_us_per_prompt_token are set \
                 but workload.frontend_workers is not"
            ),
            None => Ok(None),
            Some(0) => bail!("workload.frontend_workers must be greater than 0"),
            Some(workers) => Ok(Some(Self {
                workers: workers as usize,
                fixed: Time::from_ms(fixed_ms),
                per_prompt_token_ns: us_per_prompt_token * 1_000.0,
            })),
        }
    }

    pub(super) fn has_cost(&self) -> bool {
        self.fixed != Time::ZERO || self.per_prompt_token_ns != 0.0
    }

    fn service(&self, prompt_tokens: u64) -> Time {
        let token_ns = (self.per_prompt_token_ns * prompt_tokens as f64).round() as u64;
        Time::from_ns(self.fixed.as_ns().saturating_add(token_ns))
    }
}

/// Share the trace so a run never materializes a separate service-time vector.
#[derive(Debug)]
enum Prompts {
    Parsed(Arc<Vec<ScheduledRequest<TextGenerationDefinition>>>),
    Cached(Arc<CachedTrace>),
}

impl Prompts {
    fn tokens(&self, index: usize) -> u64 {
        let (prefix, fresh) = match self {
            Self::Parsed(rows) => {
                let text = &rows[index].definition;
                (text.session.declared_prefix_tokens(), text.prompt_tokens)
            }
            Self::Cached(trace) => {
                let (prefix, fresh, ..) = trace.shape(index);
                (prefix, fresh)
            }
        };
        u64::from(prefix) + u64::from(fresh)
    }
}

/// Heap order is by completion time, breaking ties in trace order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Completion {
    pub done: Time,
    pub index: usize,
    pub sent: Time,
}

/// One pending completion per CPU worker. With a concurrency cap, clients
/// can also hold permits while waiting for a worker. The FIFO keeps only
/// row indices and send times. Uncapped replay leaves the FIFO in the trace.
#[derive(Debug)]
pub(super) struct FrontEndQueue {
    spec: ServerFrontEnd,
    prompts: Prompts,
    free_at: Time,
    pending: BinaryHeap<Reverse<Completion>>,
    waiting: VecDeque<(usize, Time)>,
}

impl FrontEndQueue {
    pub(super) fn new(spec: ServerFrontEnd, trace: &TraceFrontend) -> Self {
        let prompts = match &trace.scheduled_requests {
            Rows::Parsed(rows) => Prompts::Parsed(rows.clone()),
            Rows::Cached(_) => Prompts::Cached(trace.cached.clone().expect("mapped text trace")),
        };
        Self {
            spec,
            prompts,
            free_at: Time::ZERO,
            pending: BinaryHeap::new(),
            waiting: VecDeque::new(),
        }
    }

    pub(super) fn len(&self) -> usize {
        self.pending.len() + self.waiting.len()
    }

    pub(super) fn has_worker(&self) -> bool {
        self.pending.len() < self.spec.workers
    }

    pub(super) fn send(&mut self, index: usize, sent: Time) {
        if self.has_worker() {
            self.start(index, sent);
        } else {
            self.waiting.push_back((index, sent));
        }
    }

    fn start(&mut self, index: usize, sent: Time) {
        let start = sent.max(self.free_at);
        let service = self.spec.service(self.prompts.tokens(index));
        let done = Time::from_ns(start.as_ns().saturating_add(service.as_ns()));
        self.pending.push(Reverse(Completion { done, index, sent }));
    }

    pub(super) fn pop_due(&mut self, now: Time) -> Option<Completion> {
        if self.pending.peek()?.0.done > now {
            return None;
        }
        let Reverse(event) = self.pending.pop()?;
        self.free_at = event.done;
        if let Some((index, sent)) = self.waiting.pop_front() {
            self.start(index, sent);
        }
        Some(event)
    }
}
