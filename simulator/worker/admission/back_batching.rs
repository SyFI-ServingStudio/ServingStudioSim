//! Back-pass batching of a whole-iteration worker (see
//! [`crate::worker::shared::back_stash`]).
//!
//! A request whose final chunk has run waits here, out of the prefill and
//! decode sets, until the step whose back pass carries its tail completes;
//! that step emits its first token.

use std::collections::HashSet;

use common::{IdMap, RequestId};
use crate::worker::kv::KvCacheStore;
use crate::worker::shared::back_stash::{BackEntry, BackStash};
use crate::worker::types::IterBatchPlan;

pub(in crate::worker) struct BackBatching {
    stash: BackStash,
    /// Steps formed so far.
    step: u64,
    /// Requests whose tail this step's back pass carries.
    flushing: HashSet<RequestId>,
    /// Finished prompts waiting for their back pass: partition and whether
    /// the episode reprocessed a retracted request.
    waiting: IdMap<RequestId, (u16, bool)>,
}

impl BackBatching {
    pub(in crate::worker) fn new(stash: BackStash) -> Self {
        Self {
            stash,
            step: 0,
            flushing: HashSet::new(),
            waiting: IdMap::default(),
        }
    }

    /// Decide this step's back pass: stash this step's tails or flush them
    /// with the stash. `front_runs`: the step schedules front work;
    /// `front_waits`: prompts are left for later steps. A front that cannot
    /// run (e.g. every waiting prompt blocked on KV the stash's own requests
    /// hold) counts as not pending, so the stash flushes instead of waiting
    /// for a step that never comes. Returns whether the step runs at all.
    pub(in crate::worker) fn plan(
        &mut self,
        kv_store: &KvCacheStore,
        batch_plan: &mut IterBatchPlan,
        front_runs: bool,
        front_waits: bool,
    ) -> bool {
        let step = self.step + 1;
        let mut current = Vec::new();
        for partition in 0..kv_store.num_partitions() as u16 {
            for request in kv_store.prefill_admits(partition) {
                let resolved = kv_store.resolved_prefill_context(request);
                let (prefix, chunk) = resolved.active_chunk();
                let finishes = chunk == resolved.remaining_prefill_tokens();
                if let Some((prefix, rows)) = self.stash.chunk_entry(
                    prefix,
                    chunk,
                    resolved.resident_prefix_tokens(),
                    prefix + resolved.remaining_prefill_tokens(),
                ) {
                    current.push(BackEntry {
                        group: usize::from(partition),
                        prefix,
                        rows,
                        request: finishes.then_some(request),
                        step,
                    });
                }
            }
        }
        self.flushing.clear();
        let flushes = self
            .stash
            .should_flush(&current, front_runs && front_waits, step);
        batch_plan.back_pass = Some(if flushes {
            let batch = self.stash.take(&current);
            self.flushing.extend(batch.requests);
            batch.groups
        } else {
            for entry in current {
                self.stash.push(entry);
            }
            self.stash.empty_pass()
        });
        let runs = front_runs || flushes;
        self.step += u64::from(runs);
        runs
    }

    /// The prompts of `partition` that waited for the back pass this step
    /// carried, each with whether it was reprocessed.
    pub(in crate::worker) fn take_flushed(&mut self, partition: u16) -> Vec<(RequestId, bool)> {
        let flushed: Vec<(RequestId, bool)> = self
            .waiting
            .iter()
            .filter(|(request, &(p, _))| p == partition && self.flushing.contains(request))
            .map(|(&request, &(_, reprocessed))| (request, reprocessed))
            .collect();
        for (request, _) in &flushed {
            self.waiting.remove(request);
        }
        flushed
    }

    /// `request`'s final chunk ran in this step: whether it now waits for a
    /// later step's back pass.
    pub(in crate::worker) fn defers(
        &mut self,
        request: RequestId,
        partition: u16,
        reprocessed: bool,
    ) -> bool {
        let defers = !self.flushing.contains(&request);
        if defers {
            self.waiting.insert(request, (partition, reprocessed));
        }
        defers
    }
}
