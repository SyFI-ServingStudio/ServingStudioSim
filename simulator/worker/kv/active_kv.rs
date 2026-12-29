//! The KV requests hold or have reserved, and the capacity it leaves.
//!
//! [`ActiveKv`] keeps each partition's resident decodes, its reservations and
//! holds, and each request's prefill context; every admission question is
//! answered here. It knows nothing of retained context: what the cache behind
//! it may keep is one number per partition, [`ActiveKv::retained_room`], and
//! retained context never counts against an admission.
//!
//! Live checkpoints (window tails and states a running decode keeps at the
//! resume positions it has passed) are soft too: they yield to every
//! reservation, but take the room left before retained context does. They are
//! never *proactively* shed: no boundary-protection policy picks which one to
//! drop first. vLLM's own work in that direction is
//! <https://github.com/vllm-project/vllm/pull/43447> and Marconi
//! (<https://arxiv.org/abs/2411.19379>).

use common::RequestId;

use crate::worker::kv::shared::host_tier::HostKvTier;
use crate::worker::kv::shared::kv_accounting::SharedKvAccounting;
use crate::worker::kv::shared::request_ledger::RequestLedger;
use crate::worker::kv::shared::resident_partition::ResidentPartitionState;
use crate::worker::kv::ResolvedPrefillContext;
use crate::worker::shared::advance_scope::{AdvanceScope, PartitionId};

mod dsa_cp;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReservationBasis {
    FullFootprint,
    BoundedFuture,
}

/// Hard-tier units one admission reserves.
pub struct KvFootprint {
    reserved_units: u64,
    /// Context tokens the reservation covers, which a host tier holds; 0 for
    /// reservations a host tier does not count (tier-read holds, bounded
    /// futures).
    context_tokens: u64,
    basis: ReservationBasis,
}

impl KvFootprint {
    #[inline]
    pub(super) fn reserved_units(&self) -> u64 {
        self.reserved_units
    }
}

/// What a partition's next decode step needs ([`ActiveKv::next_decode`]).
pub(super) struct NextDecode {
    /// The first live decode, on whose behalf retained context leaves.
    pub(super) trigger: RequestId,
    required: u64,
    /// Capacity nothing active holds or has reserved.
    free: u64,
    /// What the partition may retain once the step has run.
    pub(super) retained_room: u64,
}

impl NextDecode {
    /// Units the step lacks beside `retained` units of retained context.
    pub(super) fn shortfall(&self, retained: u64) -> u64 {
        self.required
            .saturating_sub(self.free.saturating_sub(retained))
    }
}

pub(super) struct ActiveKv {
    accounting: SharedKvAccounting,
    partitions: Vec<ResidentPartitionState>,
    ledger: RequestLedger,
    /// A HiSparse-style host tier for the requests' context
    /// ([`Self::set_host_tier`]); `None` keeps the whole cache on the GPU.
    host_tier: Option<HostKvTier>,
    /// See [`Self::set_prefill_latent`]; 0 without.
    prefill_latent_bytes_per_token: u64,
    /// What a DSA context-parallel copy charges (`active_kv/dsa_cp.rs`);
    /// `None` unless the worker runs DSA context parallel.
    dsa_cp_copy: Option<dsa_cp::DsaCpCopyCharge>,
}

impl ActiveKv {
    pub(super) fn new(num_partitions: usize, accounting: SharedKvAccounting) -> Self {
        Self {
            partitions: (0..num_partitions)
                .map(|_| ResidentPartitionState::new(accounting.clone()))
                .collect(),
            ledger: RequestLedger::new(num_partitions),
            host_tier: None,
            prefill_latent_bytes_per_token: 0,
            dsa_cp_copy: None,
            accounting,
        }
    }

    /// See [`super::KvCacheStore::with_prefill_latent`].
    pub(super) fn set_prefill_latent(&mut self, bytes_per_token: u64) {
        self.prefill_latent_bytes_per_token = bytes_per_token;
    }

    /// Whether a prefill holds its context's latent, and so reads its whole
    /// prefix from the host.
    pub(super) fn holds_prefill_latent(&self) -> bool {
        self.prefill_latent_bytes_per_token > 0
    }

    /// See [`super::KvCacheStore::with_host_tier`].
    pub(super) fn set_host_tier(&mut self, tier: HostKvTier) {
        self.host_tier = Some(tier);
    }

    /// Keep `fraction` of each partition for reads to land in: it counts as
    /// held until reads hold more. Returns each partition's area in bytes.
    pub(super) fn set_loading_areas(&mut self, fraction: f64) -> Vec<u64> {
        let bytes_per_unit = self.accounting.bytes_per_unit();
        let mut areas = Vec::new();
        for (partition, state) in self.partitions.iter().enumerate() {
            let area = (state.capacity_units() as f64 * fraction) as u64;
            self.ledger.set_loading_area(partition as PartitionId, area);
            areas.push(area * bytes_per_unit);
        }
        areas
    }

    pub(super) fn num_partitions(&self) -> usize {
        self.partitions.len()
    }

    pub(super) fn partition(&self, partition: PartitionId) -> &ResidentPartitionState {
        &self.partitions[partition as usize]
    }

    #[cfg(test)]
    pub(super) fn ledger(&self) -> &RequestLedger {
        &self.ledger
    }
}

/// What a request needs, and whether a partition has it.
impl ActiveKv {
    /// Units of the prefill latent of `tokens` context tokens; 0 unless
    /// [`Self::set_prefill_latent`].
    fn prefill_latent_units(&self, tokens: u64) -> u64 {
        let bytes = tokens
            .checked_mul(self.prefill_latent_bytes_per_token)
            .expect("prefill latent bytes overflow");
        bytes.div_ceil(self.accounting.bytes_per_unit())
    }

    /// `context_tokens` of context and every output still to come.
    pub(super) fn footprint(&self, context_tokens: u64, output_tokens: u64) -> KvFootprint {
        KvFootprint {
            reserved_units: self.accounting.footprint(context_tokens, output_tokens)
                + self.prefill_latent_units(context_tokens),
            context_tokens: context_tokens + output_tokens,
            basis: ReservationBasis::FullFootprint,
        }
    }

    /// What a tier read holds: [`Self::footprint`] and `earlier_states` more
    /// reusable states.
    pub(super) fn read_footprint(
        &self,
        context_tokens: u64,
        output_tokens: u64,
        earlier_states: u64,
    ) -> KvFootprint {
        let footprint = self.footprint(context_tokens, output_tokens);
        KvFootprint {
            reserved_units: footprint.reserved_units
                + earlier_states * self.accounting.reusable_state_units(),
            context_tokens: 0,
            ..footprint
        }
    }

    pub(super) fn bounded_future_footprint(
        &self,
        context_tokens: u64,
        remaining_output_tokens: u32,
        max_future_tokens: u32,
        page_size: u32,
    ) -> KvFootprint {
        let future_tokens = u64::from(remaining_output_tokens.min(max_future_tokens))
            .checked_add(u64::from(page_size))
            .expect("bounded-future KV footprint overflow");
        KvFootprint {
            reserved_units: self.accounting.footprint(context_tokens, future_tokens),
            context_tokens: 0,
            basis: ReservationBasis::BoundedFuture,
        }
    }

    /// Everything reserved but not resident: promises, holds, DSA copies.
    fn reserved_units(&self, partition: PartitionId) -> u64 {
        self.promised_units(partition) + self.held_units(partition)
    }

    pub(super) fn promised_units(&self, partition: PartitionId) -> u64 {
        self.ledger.partition_promised(partition)
    }

    /// What holds, and DSA context-parallel copies, take.
    pub(super) fn held_units(&self, partition: PartitionId) -> u64 {
        self.ledger.partition_held_and_copies(partition)
    }

    /// Resident and reserved, now.
    fn occupied_units(&self, partition: PartitionId) -> u64 {
        self.partition(partition).resident_units() + self.reserved_units(partition)
    }

    /// The projected decode peak and everything reserved.
    pub(super) fn projected_units(&self, partition: PartitionId) -> u64 {
        self.partition(partition).projected_peak_units() + self.reserved_units(partition)
    }

    /// Fraction of the partition's capacity that running requests hold or
    /// have reserved; with a host tier, the fuller of the two memories.
    pub(super) fn usage(&self, partition: PartitionId) -> f64 {
        let state = self.partition(partition);
        let gpu = self.occupied_units(partition) as f64 / state.capacity_units().max(1) as f64;
        self.host_tier.map_or(gpu, |tier| {
            gpu.max(tier.usage(state, self.ledger.partition_promised_context(partition)))
        })
    }

    pub(super) fn fits(&self, partition: PartitionId, footprint: &KvFootprint) -> bool {
        self.fits_units(partition, footprint.reserved_units)
            && self.host_tier.is_none_or(|tier| {
                tier.fits(
                    self.partition(partition),
                    self.ledger.partition_promised_context(partition),
                    footprint.context_tokens,
                )
            })
    }

    /// Whether `partition` takes `add` more units. Everything but a DSA
    /// context-parallel copy stays out of the copies' unused reserve
    /// (`active_kv/dsa_cp.rs`).
    pub(super) fn fits_units(&self, partition: PartitionId, add: u64) -> bool {
        let headroom = self.dsa_cp_copy_reserve_left(partition);
        self.fits_units_leaving(partition, add, 0, headroom)
    }

    /// Whether `partition` takes `add` more units once `credit` of what it
    /// already holds is released, with `headroom` units kept free.
    fn fits_units_leaving(
        &self,
        partition: PartitionId,
        add: u64,
        credit: u64,
        headroom: u64,
    ) -> bool {
        let state = self.partition(partition);
        let capacity = state.capacity_units().saturating_sub(headroom);
        let reserved = (self.reserved_units(partition) + add).saturating_sub(credit);
        state.resident_units() + reserved <= capacity
            && state.projected_peak_units() + reserved <= capacity
    }

    /// See [`super::KvCacheStore::fits_bounded_future`].
    pub(super) fn fits_bounded_future(
        &self,
        partition: PartitionId,
        footprint: &KvFootprint,
        max_future_tokens: u32,
        new_token_ratio: f64,
        decode_step_tokens: u32,
    ) -> bool {
        debug_assert_eq!(footprint.basis, ReservationBasis::BoundedFuture);
        let state = self.partition(partition);
        let protected_units = self.occupied_units(partition) + footprint.reserved_units;
        let mut running_future =
            state.bounded_future_decode_units(max_future_tokens, new_token_ratio);
        if decode_step_tokens > 0 {
            // Bounded-future admission runs on one-token pages only.
            let next_step = state.next_decode_allocation_units(1, decode_step_tokens);
            running_future = running_future.max(next_step as f64);
        }
        protected_units as f64 + running_future < state.capacity_units() as f64
    }

    /// What the next decode step needs when a decode advances up to
    /// `step_tokens`; `None` when it allocates nothing.
    pub(super) fn next_decode(
        &self,
        partition: PartitionId,
        page_size: u32,
        step_tokens: u32,
    ) -> Option<NextDecode> {
        assert!(page_size > 0, "decode page size must be positive");
        let state = self.partition(partition);
        let required = state.next_decode_allocation_units(page_size, step_tokens);
        if required == 0 {
            return None;
        }
        let trigger = state
            .first_decode_request()
            .expect("positive decode allocation requires a live request");
        let free = state
            .capacity_units()
            .saturating_sub(self.occupied_units(partition));
        // Live checkpoints keep their precedence over retained context but,
        // being soft, never count toward the shortfall.
        let retained_room = after_checkpoints(state, free.saturating_sub(required));
        Some(NextDecode {
            trigger,
            required,
            free,
            retained_room,
        })
    }
}

/// `slack` less the live checkpoints in it.
fn after_checkpoints(state: &ResidentPartitionState, slack: u64) -> u64 {
    slack - state.live_checkpoint_units().min(slack)
}

/// What active KV leaves.
impl ActiveKv {
    /// Active occupancy: whichever of the immediate and the projected total is
    /// larger, including everything reserved but not yet resident.
    pub(super) fn peak_units(&self, partition: PartitionId) -> u64 {
        let state = self.partition(partition);
        state.resident_units().max(state.projected_peak_units()) + self.reserved_units(partition)
    }

    /// Capacity active KV is not using: the whole soft budget.
    pub(super) fn soft_slack(&self, partition: PartitionId) -> u64 {
        self.partition(partition)
            .capacity_units()
            .saturating_sub(self.peak_units(partition))
    }

    /// Checkpoints live decodes have passed, clamped to the soft slack so they
    /// can never starve a resident request, only retained context.
    pub(super) fn live_checkpoint_units(&self, partition: PartitionId) -> u64 {
        self.partition(partition)
            .live_checkpoint_units()
            .min(self.soft_slack(partition))
    }

    /// What the partition may retain: the soft budget minus the live
    /// checkpoints, which are nearer-term useful and so win.
    pub(super) fn retained_room(&self, partition: PartitionId) -> u64 {
        after_checkpoints(self.partition(partition), self.soft_slack(partition))
    }

    /// [`Self::retained_room`] of a bounded-future scheduler, which reserves
    /// no decode's whole future: only what is occupied now.
    fn retained_room_now(&self, partition: PartitionId) -> u64 {
        let state = self.partition(partition);
        let slack = state
            .capacity_units()
            .saturating_sub(self.occupied_units(partition));
        after_checkpoints(state, slack)
    }
}

/// A request from its reservation to its release.
impl ActiveKv {
    /// Reserve `footprint`; returns what the partition may retain now.
    pub(super) fn reserve(
        &mut self,
        request: RequestId,
        partition: PartitionId,
        footprint: KvFootprint,
    ) -> u64 {
        self.ledger
            .promise(request, partition, footprint.reserved_units);
        if self.host_tier.is_some() && footprint.context_tokens > 0 {
            self.ledger
                .set_context(request, partition, footprint.context_tokens);
        }
        match footprint.basis {
            ReservationBasis::FullFootprint => self.retained_room(partition),
            ReservationBasis::BoundedFuture => self.retained_room_now(partition),
        }
    }

    pub(super) fn has_reservation(&self, request: RequestId) -> bool {
        self.ledger.has_promise(request)
    }

    pub(super) fn set_prefill_context(
        &mut self,
        request: RequestId,
        context: ResolvedPrefillContext,
    ) {
        self.ledger.set_prefill_context(request, context);
    }

    pub(super) fn prefill_context(&self, request: RequestId) -> Option<ResolvedPrefillContext> {
        self.ledger.prefill_context(request)
    }

    /// The session's latest admitted request, and where it is.
    pub(super) fn latest_of_session(&self, session_id: u32) -> Option<(RequestId, PartitionId)> {
        self.ledger.latest_of_session(session_id)
    }

    /// The reservation stays open until the request's last chunk.
    pub(super) fn begin_chunked_prefill(&mut self, request: RequestId) {
        self.ledger.promote_promise_to_chunked_prefill(request);
    }

    pub(super) fn schedule_prefill_chunk(
        &mut self,
        request: RequestId,
        partition: PartitionId,
        chunk_tokens: u32,
    ) {
        debug_assert!(self.ledger.has_chunked_prefill(request));
        self.ledger.schedule_prefill_chunk(request, chunk_tokens);
        self.partitions[partition as usize].add_prefill_admit(request);
    }

    pub(super) fn unschedule_prefill_chunk(&mut self, request: RequestId, partition: PartitionId) {
        self.ledger.unschedule_prefill_chunk(request);
        self.partitions[partition as usize].unschedule_prefill_admit(request);
    }

    pub(super) fn complete_prefill_chunk(&mut self, request: RequestId) {
        self.ledger.complete_prefill_chunk(request);
    }

    pub(super) fn finish_chunked_prefill(
        &mut self,
        request: RequestId,
        partition: PartitionId,
        remaining_output_tokens: u32,
    ) {
        let context_tokens = self
            .ledger
            .prefill_context(request)
            .expect("chunked prefill context must exist")
            .post_prefill_context_tokens();
        self.ledger.forget_chunked_prefill(request);
        self.commit_resident(
            request,
            partition,
            u64::from(context_tokens),
            remaining_output_tokens,
        );
    }

    /// Local full-attention KV is immediately ready.
    pub(super) fn drain_ready(&mut self) {
        for (partition, request) in self.ledger.drain_promised() {
            self.partitions[partition as usize].add_prefill_admit(request);
        }
    }

    pub(super) fn commit_resident(
        &mut self,
        request: RequestId,
        partition: PartitionId,
        post_prefill_context_tokens: u64,
        remaining_output_tokens: u32,
    ) {
        // Iter-prefill already drained this reservation; pull-decode commits
        // directly after reserve, so clearing here keeps both lifecycles on the
        // same KV-owned request→partition ledger.
        self.ledger.forget_promise(request);
        // The prompt places the request's resume positions. A pulled decode
        // has no prefill context here: its whole context was its prompt.
        let prompt_tokens = self
            .ledger
            .prefill_context(request)
            .map_or(post_prefill_context_tokens, |context| {
                u64::from(context.post_prefill_context_tokens())
            });
        self.partitions[partition as usize].begin_decode(
            request,
            post_prefill_context_tokens,
            remaining_output_tokens,
            prompt_tokens,
        );
    }

    pub(super) fn advance(&mut self, scope: AdvanceScope<'_>, steps: u32) {
        // One jump per decode: nothing reads the partition between the tokens
        // of one advance, and its charge depends only on the final length.
        let partition = match scope {
            AdvanceScope::WholePartition(partition) => {
                self.partitions[partition as usize].advance_decodes(steps);
                partition
            }
            AdvanceScope::RequestSubset {
                partition,
                request_ids,
            } => {
                debug_assert!(
                    self.ledger.all_placed_on(partition, request_ids),
                    "advance scope contains a request outside KV partition {partition}"
                );
                self.partitions[partition as usize].advance_subset(request_ids, steps);
                partition
            }
        };
        // Admission must have claimed every step's tokens before the step ran;
        // advancing never checks capacity itself.
        let state = self.partition(partition);
        debug_assert!(
            state.resident_units() <= state.capacity_units(),
            "decode advance overfilled KV partition {partition}: {} of {} units",
            state.resident_units(),
            state.capacity_units()
        );
    }

    pub(super) fn clear_prefill_admits(&mut self, partition: PartitionId) {
        self.partitions[partition as usize].clear_prefill_admits();
    }

    /// Hold `units` of `partition` for `request`'s `kv_tokens` of context;
    /// returns what the partition may retain now.
    pub(super) fn hold(
        &mut self,
        request: RequestId,
        partition: PartitionId,
        units: u64,
        kv_tokens: u64,
    ) -> u64 {
        self.ledger.hold(request, partition, units, kv_tokens);
        self.retained_room(partition)
    }

    /// Hold `request`'s `kv_tokens` of prefilled context for a decode pull.
    /// A chunked prefill's reservation, still open at its last chunk, becomes
    /// the hold; a whole-prompt prefill drained its promise at admission.
    pub(super) fn hold_context(
        &mut self,
        request: RequestId,
        partition: PartitionId,
        kv_tokens: u64,
    ) {
        self.ledger.forget_chunked_prefill(request);
        let units = self.accounting.held_while_running(kv_tokens, 1);
        self.ledger.hold(request, partition, units, kv_tokens);
    }

    /// End `request`'s hold; returns where it was and its context tokens.
    pub(super) fn end_hold(&mut self, request: RequestId) -> Option<(PartitionId, u64)> {
        self.ledger.take_held(request)
    }

    pub(super) fn take_prefill_context(
        &mut self,
        request: RequestId,
    ) -> Option<ResolvedPrefillContext> {
        self.ledger.take_prefill_context(request)
    }

    /// Let go of everything `request` holds; returns its prefill context.
    pub(super) fn release(
        &mut self,
        request: RequestId,
        partition: PartitionId,
    ) -> Option<ResolvedPrefillContext> {
        self.ledger.take_held(request);
        self.ledger.forget_promise(request);
        self.ledger.forget_chunked_prefill(request);
        self.partitions[partition as usize].release_decode(request);
        self.ledger.forget_placement(request);
        self.ledger.clear_cp_copy(request);
        self.ledger.take_prefill_context(request)
    }

    /// [`Self::release`] of a request wherever it is, also when this
    /// iteration scheduled its prefill; returns where it was placed (`None`:
    /// nowhere) and its prefill context.
    pub(super) fn release_placed(
        &mut self,
        request: RequestId,
    ) -> (Option<PartitionId>, Option<ResolvedPrefillContext>) {
        self.ledger.clear_cp_copy(request);
        let placed = self.ledger.forget_placement(request);
        if let Some(partition) = placed {
            let state = &mut self.partitions[partition as usize];
            state.release_decode(request);
            state.remove_prefill_admit(request);
            self.ledger.forget_promise(request);
        } else {
            self.ledger.take_held(request);
        }
        self.ledger.forget_chunked_prefill(request);
        (placed, self.ledger.take_prefill_context(request))
    }

    pub(super) fn request_kv_weight(&self, request: RequestId) -> u64 {
        self.ledger
            .promised_charge(request)
            .or_else(|| {
                let partition = self.ledger.placement(request)?;
                self.partition(partition).decode_charge(request)
            })
            .unwrap_or(0)
    }

    pub(super) fn status_active(&self, partition: PartitionId) -> u32 {
        let state = self.partition(partition);
        let scheduled_chunked_prefills = state
            .iter_prefill_admits()
            .filter(|request| self.ledger.has_chunked_prefill(*request))
            .count() as u32;
        state.live_decode_count()
            + self.ledger.partition_promised_count(partition)
            + state.prefill_admit_count()
            - scheduled_chunked_prefills
    }
}
