//! DSA context-parallel placement: which of this step's prefill chunks run
//! context-parallel over every attention DP rank, and what each such chunk
//! must broadcast first.
//!
//! Owns, per formation and after the partitions filled their chunks:
//!
//! 1. **Classification.** A chunk whose append exceeds
//!    [`DsaCpConfig::threshold_append`] (strictly) runs context-parallel when
//!    every other rank takes the request's DSA copy at the chunk's context
//!    end; otherwise it stays on its owner (DP). The chosen chunks go to
//!    [`IterBatchPlan::dsa_cp`] in partition, then admit order; execution
//!    splits each over the ranks. Decode keeps running beside them.
//! 2. **Broadcast.** The owner broadcasts the prefix the other ranks do not
//!    yet hold: each context-parallel chunk all-gathers its own new KV, so
//!    after it every rank holds `prefix + append`.
//! 3. **Copies.** The copy is charged at the chunk's context end on every
//!    rank but the owner and kept until the prefill ends.
//! 4. **Delay.** With [`DsaCpConfig::small_max_iterations`] > 0, a step with
//!    no context-parallel chunk takes back its small chunks (append at most
//!    the threshold) so they can join a later context-parallel step, each at
//!    most that many times in a row, and never when that would leave the step
//!    without work. A taken-back fresh prompt stays admitted (its KV
//!    reserved) as a started prompt with nothing processed.
//!
//! Does not own: the split over ranks (execution), the copy's bytes (KV) or
//! its pricing (L4).

use std::collections::HashMap;

use crate::common::{RequestId, Time};
use crate::worker::kv::ChunkedPrefillKv;
use crate::worker::types::{DsaCpPlanned, IterBatchPlan};

use super::AdmissionCandidate;

/// Resolved knobs (worker `dsa_cp*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DsaCpConfig {
    /// A chunk runs context-parallel only when its append exceeds this.
    pub threshold_append: u32,
    /// Consecutive steps a small chunk may be taken back; 0 runs it at once.
    pub small_max_iterations: u32,
    /// Share of each rank's capacity kept for copies, in parts per million.
    pub copy_reserve_ppm: u32,
    /// What of a context-parallel chunk runs on the segments' ranks.
    pub scope: crate::contract::DsaCpScope,
}

pub(crate) struct DsaPlacement {
    config: DsaCpConfig,
    /// Context tokens of each prefilling request every rank holds DSA KV for.
    synced: HashMap<RequestId, u32>,
    /// Consecutive steps each small chunk was taken back.
    deferred: HashMap<RequestId, u32>,
    /// This formation's scheduled chunks' candidates, by partition: what a
    /// taken-back chunk re-enters its partition's started prompts as.
    scheduled: Vec<(u16, AdmissionCandidate)>,
}

impl DsaPlacement {
    pub(crate) fn new(config: DsaCpConfig) -> Self {
        Self {
            config,
            synced: HashMap::new(),
            deferred: HashMap::new(),
            scheduled: Vec::new(),
        }
    }

    /// A formation starts: forget the last one's scheduled chunks.
    pub(crate) fn begin_formation(&mut self, batch_plan: &mut IterBatchPlan) {
        self.scheduled.clear();
        batch_plan.dsa_cp.clear();
    }

    /// `candidate`'s chunk was scheduled on `partition`.
    pub(crate) fn note_scheduled(&mut self, partition: u16, candidate: AdmissionCandidate) {
        self.scheduled.push((partition, candidate));
    }

    /// Classify the filled chunks, plan broadcasts and copies, and apply the
    /// delay rule (module doc).
    pub(crate) fn place<K: ChunkedPrefillKv>(
        &mut self,
        kv_store: &mut K,
        batch_plan: &mut IterBatchPlan,
        started_prefills: &mut [Vec<AdmissionCandidate>],
        now: Time,
    ) {
        let num_partitions = kv_store.num_partitions() as u16;
        let mut small = Vec::new();
        for partition in 0..num_partitions {
            let mut admits = Vec::new();
            kv_store.visit_prefill_admits(partition, |request| admits.push(request));
            for request in admits {
                let (prefix, append) = kv_store.resolved_prefill_context(request).active_chunk();
                if append <= self.config.threshold_append {
                    small.push((partition, request));
                    continue;
                }
                let context = prefix + append;
                if !kv_store.dsa_cp_copy_fits(request, partition, context) {
                    continue;
                }
                kv_store.set_dsa_cp_copy(request, partition, context, now);
                let held = self.synced.insert(request, context).unwrap_or(0);
                self.deferred.remove(&request);
                batch_plan.dsa_cp.push(DsaCpPlanned {
                    owner: partition,
                    request,
                    broadcast_prefix_tokens: prefix.saturating_sub(held),
                });
            }
        }
        if !batch_plan.dsa_cp.is_empty() {
            for (_, request) in &small {
                self.deferred.remove(request);
            }
            return;
        }
        if self.config.small_max_iterations == 0 || small.is_empty() {
            return;
        }
        let limit = self.config.small_max_iterations;
        let (take_back, run): (Vec<_>, Vec<_>) = small
            .into_iter()
            .partition(|(_, request)| self.deferred.get(request).copied().unwrap_or(0) < limit);
        let decodes = (0..num_partitions).any(|partition| {
            batch_plan.partition_runs_decode(partition) && kv_store.has_live_decode(partition)
        });
        let other_prefill = prefill_admit_count(kv_store, num_partitions) > take_back.len();
        for (_, request) in &run {
            self.deferred.remove(request);
        }
        if take_back.is_empty() || !(decodes || other_prefill) {
            for (_, request) in &take_back {
                self.deferred.remove(request);
            }
            return;
        }
        for (partition, request) in take_back {
            kv_store.unschedule_prefill_chunk(request, partition);
            *self.deferred.entry(request).or_insert(0) += 1;
            let started = &mut started_prefills[usize::from(partition)];
            if !started
                .iter()
                .any(|candidate| candidate.request_id == request)
            {
                let candidate = self
                    .scheduled
                    .iter()
                    .find(|(p, candidate)| *p == partition && candidate.request_id == request)
                    .map(|&(_, candidate)| candidate)
                    .expect("a scheduled chunk noted its candidate");
                started.push(candidate);
            }
        }
    }

    /// `request`'s chunk completed; `finished` when its prefill did.
    pub(crate) fn complete_chunk<K: ChunkedPrefillKv>(
        &mut self,
        kv_store: &mut K,
        request: RequestId,
        finished: bool,
    ) {
        if finished {
            kv_store.clear_dsa_cp_copy(request);
            self.synced.remove(&request);
            self.deferred.remove(&request);
        }
    }

    /// `request` left before finishing its prefill.
    pub(crate) fn forget(&mut self, request: RequestId) {
        self.synced.remove(&request);
        self.deferred.remove(&request);
    }
}

fn prefill_admit_count<K: ChunkedPrefillKv>(kv_store: &K, num_partitions: u16) -> usize {
    let mut count = 0;
    for partition in 0..num_partitions {
        kv_store.visit_prefill_admits(partition, |_| count += 1);
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::contract::kv_layout::{KvCacheLayout, KvCachePart, KvPrecision};
    use crate::common::SessionInput;
    use crate::worker::kv::{KvAccounting, KvCacheStore, KvStore, PrefixKv};

    const RANKS: u16 = 8;

    fn config() -> DsaCpConfig {
        DsaCpConfig {
            threshold_append: 512,
            small_max_iterations: 0,
            copy_reserve_ppm: 0,
            scope: crate::contract::DsaCpScope::Layer,
        }
    }

    /// 8 ranks of `capacity` token units; a copy charges one unit per token.
    fn store(capacity: u64) -> KvCacheStore {
        KvCacheStore::without_prefix_cache(
            usize::from(RANKS),
            KvAccounting::tokens_for_test(capacity),
            None,
        )
        .with_dsa_cp_copy(
            &KvCacheLayout::new().with_part(KvCachePart::per_token(
                "kv",
                1,
                KvPrecision::FP8_E4M3,
            )),
            0.0,
        )
    }

    fn candidate(request: RequestId, prompt: u32) -> AdmissionCandidate {
        AdmissionCandidate {
            request_id: request,
            enqueue_sequence: u64::from(request.0),
            fresh_prompt_tokens: prompt,
            remaining_output_tokens: 8,
            session_input: SessionInput::Standalone,
            conversation_start_time: Time::ZERO,
            resident_prefix_tokens: 0,
            retracted: false,
        }
    }

    /// Admit a `prompt`-token request on `partition` and schedule its first
    /// `chunk` tokens.
    fn start(
        kv_store: &mut KvCacheStore,
        placement: &mut DsaPlacement,
        request: u32,
        partition: u16,
        prompt: u32,
        chunk: u32,
    ) -> RequestId {
        let request = RequestId(request);
        let resolved =
            kv_store.preview_prefill_context(partition, prompt, SessionInput::Standalone);
        let footprint = kv_store.footprint(request, prompt, 8);
        kv_store.reserve_chunked_prefill_context(
            request,
            partition,
            resolved,
            footprint,
            Time::ZERO,
        );
        kv_store.schedule_prefill_chunk(request, partition, chunk);
        placement.note_scheduled(partition, candidate(request, prompt));
        request
    }

    fn plan() -> IterBatchPlan {
        let mut plan = IterBatchPlan::default();
        plan.reset_decode_participation(usize::from(RANKS), true);
        plan
    }

    fn started() -> Vec<Vec<AdmissionCandidate>> {
        vec![Vec::new(); usize::from(RANKS)]
    }

    /// `place` after the chunks were noted (a real formation clears the notes
    /// in `begin_formation` before scheduling).
    fn place(
        placement: &mut DsaPlacement,
        kv_store: &mut KvCacheStore,
        plan: &mut IterBatchPlan,
        started: &mut [Vec<AdmissionCandidate>],
    ) {
        plan.dsa_cp.clear();
        placement.place(kv_store, plan, started, Time::ZERO);
    }

    /// Catches a chunk at the threshold going context-parallel, a copy
    /// charged on the owner, or decode stopped beside a context-parallel
    /// chunk.
    #[test]
    fn only_a_chunk_past_the_threshold_runs_context_parallel_and_charges_its_peers() {
        let mut kv_store = store(100_000);
        let mut placement = DsaPlacement::new(config());
        let at = start(&mut kv_store, &mut placement, 0, 2, 4_000, 512);
        let past = start(&mut kv_store, &mut placement, 1, 3, 4_000, 513);
        let mut batch_plan = plan();
        place(&mut placement, &mut kv_store, &mut batch_plan, &mut started());
        assert_eq!(
            batch_plan.dsa_cp,
            vec![DsaCpPlanned {
                owner: 3,
                request: past,
                broadcast_prefix_tokens: 0,
            }]
        );
        assert_eq!(kv_store.dsa_cp_copy_of(past), Some((0xff & !(1 << 3), 513)));
        assert_eq!(kv_store.dsa_cp_copy_of(at), None);
        assert!((0..RANKS).all(|p| batch_plan.partition_runs_decode(p)));
    }

    /// Catches a chunk going context-parallel without room for its copies.
    #[test]
    fn a_chunk_whose_copy_does_not_fit_stays_on_its_owner() {
        // 1000 units per rank; rank 0 already reserves 600 of them.
        let mut kv_store = store(1_000);
        let mut placement = DsaPlacement::new(config());
        start(&mut kv_store, &mut placement, 0, 0, 600, 100);
        let long = start(&mut kv_store, &mut placement, 1, 1, 900, 900);
        let mut batch_plan = plan();
        place(&mut placement, &mut kv_store, &mut batch_plan, &mut started());
        assert!(batch_plan.dsa_cp.is_empty());
        assert_eq!(kv_store.dsa_cp_copy_of(long), None);
    }

    /// Catches a prefix broadcast twice, or a DP chunk's new tokens never
    /// reaching the other ranks.
    #[test]
    fn each_prefix_token_is_broadcast_once_and_the_copy_lives_to_the_prefill_end() {
        let mut kv_store = store(100_000);
        let mut placement = DsaPlacement::new(config());
        let request = start(&mut kv_store, &mut placement, 0, 4, 4_000, 1_000);
        let mut got = Vec::new();
        // Chunks: 1000 (CP), 1000 (CP), 200 (DP: under the threshold),
        // 1000 (CP: broadcasts the 200 the DP chunk left on the owner).
        for (step, chunk) in [1_000, 1_000, 200, 1_000].into_iter().enumerate() {
            if step > 0 {
                kv_store.schedule_prefill_chunk(request, 4, chunk);
            }
            let mut batch_plan = plan();
            place(&mut placement, &mut kv_store, &mut batch_plan, &mut started());
            if let Some(planned) = batch_plan.dsa_cp.first() {
                got.push(planned.broadcast_prefix_tokens);
            }
            kv_store.complete_prefill_chunk(request);
            placement.complete_chunk(&mut kv_store, request, false);
            kv_store.clear_prefill_admits(4);
            assert!(kv_store.dsa_cp_copy_of(request).is_some());
        }
        assert_eq!(got, [0, 0, 200]);
        placement.complete_chunk(&mut kv_store, request, true);
        assert_eq!(kv_store.dsa_cp_copy_of(request), None);
    }

    fn resident_decode(kv_store: &mut KvCacheStore, request: u32, partition: u16) {
        let request = RequestId(request);
        let footprint = kv_store.footprint(request, 100, 8);
        KvStore::reserve(kv_store, request, partition, footprint, Time::ZERO);
        kv_store.commit_resident(request, partition, 100, 8);
    }

    /// Catches a small chunk delayed past its limit, kept back beside a
    /// context-parallel step, or taken back from a step it alone fills.
    #[test]
    fn delay_takes_a_small_chunk_back_at_most_n_times_and_never_empties_a_step() {
        let mut placement = DsaPlacement::new(DsaCpConfig {
            small_max_iterations: 2,
            ..config()
        });
        let mut kv_store = store(100_000);
        resident_decode(&mut kv_store, 9, 5);
        // A fresh prompt finishing in this chunk: taken back, it re-enters
        // its partition's started prompts with nothing processed.
        let small = start(&mut kv_store, &mut placement, 0, 1, 300, 300);
        let mut started = started();
        for _ in 0..2 {
            let mut batch_plan = plan();
            place(&mut placement, &mut kv_store, &mut batch_plan, &mut started);
            assert!(!kv_store.has_prefill_admit(1));
            assert_eq!(
                kv_store.resolved_prefill_context(small).active_chunk(),
                (0, 0)
            );
            assert_eq!(started[1].len(), 1);
            assert_eq!(started[1][0].request_id, small);
            kv_store.schedule_prefill_chunk(small, 1, 300);
        }
        // The third time it has waited its two steps and runs.
        let mut batch_plan = plan();
        place(&mut placement, &mut kv_store, &mut batch_plan, &mut started);
        assert!(kv_store.has_prefill_admit(1));
        // A step with a context-parallel chunk runs every small chunk.
        start(&mut kv_store, &mut placement, 1, 2, 4_000, 1_000);
        let mut batch_plan = plan();
        place(&mut placement, &mut kv_store, &mut batch_plan, &mut started);
        assert_eq!(batch_plan.dsa_cp.len(), 1);
        assert!(kv_store.has_prefill_admit(1));

        // No decode and nothing else to run: the small chunk is not taken
        // back, since the step would be empty.
        let mut kv_store = store(100_000);
        let mut placement = DsaPlacement::new(placement.config);
        start(&mut kv_store, &mut placement, 0, 1, 300, 300);
        let mut batch_plan = plan();
        place(&mut placement, &mut kv_store, &mut batch_plan, &mut started.clone());
        assert!(kv_store.has_prefill_admit(1));
    }
}
