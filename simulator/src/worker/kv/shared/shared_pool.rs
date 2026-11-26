//! A Mooncake-like shared host-DRAM pool behind the prefix caches of a PD
//! deployment's prefill instances (`shared_pool` on a `pd` deployment).
//!
//! Mooncake Store aggregates the DRAM segments its clients contribute into one
//! cluster-wide pool that a master manages (object index, placement,
//! eviction); any client reads an object from whichever segment holds it.
//! Here each prefill instance (a pipeline head's one partition) contributes
//! one segment, and the pool is one [`Tier`] — one ledger, one session index,
//! one LRU — whose capacity is the sum of the segments. Each member's
//! [`TierChain`](super::tier_chain::TierChain) is `HBM -> pool -> its own
//! SSD`: the pool takes the place of the private DRAM tier with the same
//! [`TierWrites`](super::tier_chain::TierWrites) semantics (default
//! `hbm-evictions-exclusive`, the victim; `every-context` is Mooncake's
//! write-through put), so every chain operation (victim merge, write-through,
//! read, cut, invalidate) runs unchanged on it.
//!
//! - **Placement** ([`Tier::place`](super::tier_chain)): an entry goes to the
//!   writer's own segment when it has room, else (a writer without one, a PD
//!   decode, first tries its own node's segments) to the least full segment
//!   with room; when none has room the pool evicts its least recently used
//!   entry, whichever segment holds it, until one does.
//! - **Demotion**: an entry the pool evicts goes, by the existing DRAM -> SSD
//!   rule (only to a victim SSD, `ssd_tier_writes: dram-evictions`), to the
//!   SSD of the member whose segment held it: the bytes sit in that node's
//!   host memory, and its local SSD is the one they can reach without the
//!   fabric. The pool therefore keeps every member's SSD tier too, so one
//!   member's write can demote into another's; that change is logged in the
//!   owner's `prefix_cache_event` stream at its next tier event.
//! - **Cost**: a read or write between a GPU and a segment on its own node
//!   (NVLink domain) is the host link, as the private DRAM tier's: a reader's
//!   reads queue FIFO on its own channel at the DRAM bandwidth, and a write
//!   from a prefill instance is free (only counted). A segment on another
//!   node is reached over the inter-node fabric through the shared
//!   [`GpuCluster`](crate::worker::GpuCluster) (kinds `pd_pool_read` /
//!   `pd_pool_write`, each stage GPU moving its own slice); such a write's
//!   entry is readable when it lands. A PD decode's write-back
//!   ([`TierChain::put_round`](super::tier_chain::TierChain::put_round))
//!   costs its rank's host link at the DRAM bandwidth (the whole round over
//!   its GPUs, FIFO per rank) or the fabric. A cluster built for one NVLink
//!   domain has no inter curve: a deployment across domains must profile it.
//! - **Units**: tier tokens, one prefill GPU's bytes, so every member stores
//!   the same bytes per token and state.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use crate::common::Time;
use crate::worker::gpu_cluster::SharedGpuCluster;

use super::tier_chain::{tier_channel_time, PoolTier, Tier, TierBytes, TierEvent, WriterSite};

/// The shared handle every member's chain, the deployment and the PD flow
/// hold.
pub type SharedDramPool = Rc<RefCell<SharedTierPool>>;

/// One prefill instance's part of the pool.
struct PoolMember {
    /// Its SSD tier, behind the pool.
    ssd: Option<Tier>,
    /// Its tier changes, when recorded, until its chain takes them.
    events: Option<Vec<TierEvent>>,
    /// When its host link's DRAM read channel is next free.
    channel_free: Time,
    /// Each stage's comm group, stage 0 first; empty until attached.
    groups: Rc<[u16]>,
    /// Its node (NVLink domain); `None` until attached.
    node: Option<u16>,
}

/// The pool's state; see the module docs.
#[derive(Default)]
pub struct SharedTierPool {
    /// The pool's DRAM, one segment per member; `None` until the first joins.
    dram: Option<Tier>,
    members: Vec<PoolMember>,
    /// What each member stores per token and state, and a state in tier tokens.
    bytes: Option<(TierBytes, u64)>,
    cluster: Option<SharedGpuCluster>,
    /// Each PD decode rank's host link writing into a segment on its node.
    writer_channels: HashMap<u16, Time>,
}

impl std::fmt::Debug for SharedTierPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedTierPool")
            .field("members", &self.members.len())
            .field(
                "capacity_units",
                &self.dram.as_ref().map_or(0, |dram| dram.capacity),
            )
            .finish()
    }
}

impl SharedTierPool {
    pub fn shared() -> SharedDramPool {
        Rc::new(RefCell::new(Self::default()))
    }

    /// Members joined so far.
    pub fn len(&self) -> usize {
        self.members.len()
    }

    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }

    /// A member contributes `dram` as its segment and keeps `ssd` here;
    /// returns its member (and segment) index.
    pub(super) fn join(
        &mut self,
        dram: Tier,
        ssd: Option<Tier>,
        bytes: TierBytes,
        state_tokens: u64,
    ) -> usize {
        match self.bytes {
            Some(joined) => assert_eq!(
                joined,
                (bytes, state_tokens),
                "every shared-pool member stores the same bytes per token and state"
            ),
            None => self.bytes = Some((bytes, state_tokens)),
        }
        assert!(
            self.members
                .first()
                .is_none_or(|member| member.ssd.is_some() == ssd.is_some()),
            "every shared-pool member has an SSD, or none does"
        );
        let member = self.members.len();
        let segment = super::tier_chain::Segment {
            capacity: dram.capacity,
            used: 0,
            node: None,
            used_tokens: 0,
            earlier_states: 0,
            counters: Default::default(),
        };
        match &mut self.dram {
            Some(pool) => {
                assert_eq!(
                    pool.spec(),
                    dram.spec(),
                    "every shared-pool member contributes the same segment"
                );
                pool.capacity += dram.capacity;
                pool.segments.push(segment);
            }
            None => {
                let mut pool = dram;
                pool.segments.push(segment);
                self.dram = Some(pool);
            }
        }
        self.members.push(PoolMember {
            ssd,
            events: None,
            channel_free: Time::ZERO,
            groups: Rc::from(Vec::new()),
            node: None,
        });
        member
    }

    /// Wire the pool to the deployment's `cluster` once its members are
    /// built: member `m`'s stages send and receive on `member_groups[m]`,
    /// and its node is stage 0's NVLink domain.
    pub fn attach(&mut self, cluster: SharedGpuCluster, member_groups: Vec<Rc<[u16]>>) {
        assert_eq!(
            member_groups.len(),
            self.members.len(),
            "one comm-group list per shared-pool member"
        );
        for (index, groups) in member_groups.into_iter().enumerate() {
            let node = groups
                .first()
                .and_then(|&gid| cluster.borrow().group_domain(gid));
            self.members[index].groups = groups;
            self.members[index].node = node;
            if let Some(dram) = &mut self.dram {
                dram.segments[index].node = node;
            }
        }
        self.cluster = Some(cluster);
    }

    /// Member `member`'s node, once attached.
    pub fn member_node(&self, member: usize) -> Option<u16> {
        self.members[member].node
    }

    /// Where the pool holds a context the session's prompt sharing
    /// `declared` tokens resumes from: `Some(node of its segment)`, `None`
    /// without a hit. For the PD router.
    pub fn hit_node(&self, session_id: u32, declared: u64) -> Option<Option<u16>> {
        let entry = self.dram.as_ref()?.entries.get(&session_id)?;
        let resumes = entry
            .resume_state(declared)
            .is_some_and(|state| state.at > 0);
        resumes.then(|| self.dram.as_ref().unwrap().segments[entry.segment].node)
    }

    pub(super) fn tier(&self, which: PoolTier, member: usize) -> &Tier {
        match which {
            PoolTier::Dram => self.dram.as_ref().expect("a joined pool"),
            PoolTier::Ssd => self.members[member]
                .ssd
                .as_ref()
                .expect("a pooled SSD tier"),
        }
    }

    pub(super) fn tier_mut(&mut self, which: PoolTier, member: usize) -> &mut Tier {
        match which {
            PoolTier::Dram => self.dram.as_mut().expect("a joined pool"),
            PoolTier::Ssd => self.members[member]
                .ssd
                .as_mut()
                .expect("a pooled SSD tier"),
        }
    }

    pub(super) fn record_events(&mut self, member: usize) {
        self.members[member].events.get_or_insert_with(Vec::new);
    }

    pub(super) fn take_events(&mut self, member: usize) -> Vec<TierEvent> {
        self.members[member]
            .events
            .as_mut()
            .map(std::mem::take)
            .unwrap_or_default()
    }

    pub(super) fn push_event(&mut self, member: usize, event: TierEvent) {
        if let Some(events) = &mut self.members[member].events {
            events.push(event);
        }
    }

    pub(super) fn channel_free(&self, member: usize) -> Time {
        self.members[member].channel_free
    }

    pub(super) fn set_channel_free(&mut self, member: usize, free: Time) {
        self.members[member].channel_free = free;
    }

    /// Where member `member`'s writes go first: its own segment.
    pub(super) fn member_site(&self, member: usize) -> WriterSite {
        WriterSite {
            own: Some(member),
            node: self.members[member].node,
        }
    }

    /// Where a PD decode rank's writes (comm group `gid`) go first: a
    /// segment on its node.
    pub(super) fn group_site(&self, gid: u16) -> WriterSite {
        WriterSite {
            own: None,
            node: self
                .cluster
                .as_ref()
                .and_then(|cluster| cluster.borrow().group_domain(gid)),
        }
    }

    /// Take `fraction` of member `member`'s segment out of the pool for its
    /// DRAM loading area; returns its size in tier tokens.
    pub(super) fn carve(&mut self, member: usize, fraction: f64) -> u64 {
        let dram = self.dram.as_mut().expect("a joined pool");
        let segment = &mut dram.segments[member];
        let size = (segment.capacity as f64 * fraction) as u64;
        assert!(
            segment.used == 0,
            "a loading area is carved before the pool holds anything"
        );
        segment.capacity -= size;
        dram.capacity -= size;
        size
    }

    /// Whether `segment` sits on another node than member `member`.
    pub(super) fn is_remote(&self, member: usize, segment: usize) -> bool {
        let segment_node = self
            .dram
            .as_ref()
            .and_then(|dram| dram.segments[segment].node);
        let node = self.members[member].node;
        node.is_some() && segment_node.is_some() && node != segment_node
    }

    /// One GPU's bytes of `units` tier tokens.
    fn slice_bytes(&self, units: u64) -> u64 {
        let (bytes, _) = self.bytes.expect("a joined pool");
        units * bytes.per_token.max(1)
    }

    fn cluster(&self) -> std::cell::RefMut<'_, crate::worker::GpuCluster> {
        self.cluster
            .as_ref()
            .expect("a shared pool spanning nodes is attached to the cluster")
            .borrow_mut()
    }

    /// When a write of `units` tier tokens from `site` into `segment`,
    /// started at `now`, is in place: `Some` only for a member writing to a
    /// segment on another node (each stage's slice over the fabric to the
    /// owner's same stage); a write on its own node is free, and a decode's
    /// write is priced by [`Self::price_group_write`].
    pub(super) fn price_write(
        &mut self,
        site: WriterSite,
        segment: usize,
        units: u64,
        now: Time,
    ) -> Option<Time> {
        let member = site.own?;
        if !self.is_remote(member, segment) {
            return None;
        }
        let bytes = self.slice_bytes(units);
        let pairs: Vec<(u16, u16)> = self.stage_pairs(member, segment);
        let mut cluster = self.cluster();
        Some(
            pairs
                .into_iter()
                .map(|(from, to)| {
                    cluster.submit_transfer(now, from, to, bytes, "pd_pool_write", "")
                })
                .fold(now, Time::max),
        )
    }

    /// When a read of `units` tier tokens by member `reader` from `segment`
    /// on another node, starting at `start`, lands: each stage's slice over
    /// the fabric from the owner's same stage.
    pub(super) fn price_remote_read(
        &mut self,
        reader: usize,
        segment: usize,
        units: u64,
        start: Time,
    ) -> Time {
        let bytes = self.slice_bytes(units);
        let pairs: Vec<(u16, u16)> = self.stage_pairs(segment, reader);
        let mut cluster = self.cluster();
        pairs
            .into_iter()
            .map(|(from, to)| cluster.submit_transfer(start, from, to, bytes, "pd_pool_read", ""))
            .fold(start, Time::max)
    }

    /// `(from, to)` comm groups of each stage between two members.
    fn stage_pairs(&self, from: usize, to: usize) -> Vec<(u16, u16)> {
        let (from, to) = (&self.members[from].groups, &self.members[to].groups);
        assert_eq!(
            from.len(),
            to.len(),
            "shared-pool members have the same stages"
        );
        from.iter().copied().zip(to.iter().copied()).collect()
    }

    /// When a PD decode rank's (comm group `gid`) write of a round of
    /// `units` tier tokens into `segment`, started at `now`, is in place. On
    /// the segment's node: the round's bytes on every stage GPU of the
    /// member, over the rank's GPUs' host links at the DRAM bandwidth, FIFO
    /// per rank. On another node: a scatter of each stage's slice over the
    /// fabric to the owner's stages.
    pub(super) fn price_group_write(
        &mut self,
        gid: u16,
        segment: usize,
        units: u64,
        now: Time,
    ) -> Time {
        let bytes = self.slice_bytes(units);
        let owner_groups = Rc::clone(&self.members[segment].groups);
        let writer = self.group_site(gid);
        let segment_node = self
            .dram
            .as_ref()
            .and_then(|dram| dram.segments[segment].node);
        if writer.node.is_some() && segment_node.is_some() && writer.node != segment_node {
            let destinations: Vec<(u16, u64)> =
                owner_groups.iter().map(|&group| (group, bytes)).collect();
            return self
                .cluster()
                .submit_scatter(now, gid, &destinations, "pd_pool_write", "");
        }
        let gpus = self
            .cluster
            .as_ref()
            .map_or(1, |cluster| cluster.borrow().group_gpus(gid))
            .max(1);
        let stages = owner_groups.len().max(1) as f64;
        let gb_per_s = self
            .dram
            .as_ref()
            .expect("a joined pool")
            .spec()
            .read_gb_per_s;
        let channel = self.writer_channels.entry(gid).or_insert(Time::ZERO);
        let start = (*channel).max(now);
        let ready = start + tier_channel_time(bytes as f64 * stages / f64::from(gpus), gb_per_s);
        *channel = ready;
        ready
    }
}

#[cfg(test)]
mod tests {
    use super::super::kv_accounting::ResumePositions;
    use super::super::state_retention::{StateRetention, StateTag};
    use super::super::tier_chain::{
        LeavingContext, RoundContext, TierChain, TierSpec, TierStateOptions, TierWrites, DRAM_TIER,
    };
    use super::*;
    use crate::worker::gpu_cluster::{ClusterNetwork, CostSource, GpuCluster, NvlPlacement};

    const SSD: &str = "ssd";

    fn spec(name: &'static str, gb: f64, gb_per_s: f64, writes: TierWrites) -> TierSpec {
        TierSpec {
            name,
            capacity_gb: gb,
            read_gb_per_s: gb_per_s,
            writes,
        }
    }

    /// One member of `pool`: 1000 B per token, a 1000-token segment read at
    /// 1000 tokens per ms, and a 10 000-token SSD behind it when `ssd`.
    fn member(pool: &SharedDramPool, dram: TierWrites, ssd: Option<TierWrites>) -> TierChain {
        let mut specs = vec![spec(DRAM_TIER, 1e-3, 1.0, dram)];
        specs.extend(ssd.map(|writes| spec(SSD, 1e-2, 0.1, writes)));
        TierChain::pooled(
            &specs,
            TierBytes {
                per_token: 1000,
                state: 0,
            },
            StateRetention::Latest { k: 1 },
            1,
            TierStateOptions::default(),
            pool,
        )
    }

    /// A cluster whose GPU `g` is on NVLink domain `domains[g]`, NVLink at
    /// 10 GB/s and the fabric at 0.1 GB/s; the first GPUs are the members',
    /// one each, and attach `pool` with each member's one-stage group.
    fn attach(pool: &SharedDramPool, domains: Vec<u16>) -> SharedGpuCluster {
        let members = pool.borrow().len();
        let network =
            ClusterNetwork::by_domain(CostSource::analytic(10.0), CostSource::analytic(0.1))
                .with_placement(NvlPlacement::Explicit(domains.clone()));
        let cluster: SharedGpuCluster = Rc::new(RefCell::new(GpuCluster::new(network)));
        let groups = (0..members as u16)
            .map(|worker| {
                let mut cluster = cluster.borrow_mut();
                let base = cluster.allocate(0, worker, 1, "test-gpu", "prefill");
                Rc::from(vec![cluster.register_comm_group(base, 1, "prefill", worker)])
            })
            .collect();
        pool.borrow_mut().attach(Rc::clone(&cluster), groups);
        cluster
    }

    fn at(tokens: u64) -> ResumePositions {
        ResumePositions::at_state(tokens)
    }

    fn leaving(session_id: u32, tokens: u64) -> LeavingContext {
        LeavingContext {
            session_id,
            positions: at(tokens),
            end: StateTag::default(),
            earlier: Vec::new(),
        }
    }

    fn round(tokens: u64) -> RoundContext {
        RoundContext {
            positions: at(tokens),
            prompt_end: tokens,
            shared: 0,
        }
    }

    /// The segment holding `session` in the pool, if any.
    fn segment_of(pool: &SharedDramPool, session: u32) -> Option<usize> {
        let pool = pool.borrow();
        pool.dram
            .as_ref()?
            .entries
            .get(&session)
            .map(|entry| entry.segment)
    }

    fn segment_used(pool: &SharedDramPool) -> Vec<u64> {
        let pool = pool.borrow();
        pool.dram
            .as_ref()
            .unwrap()
            .segments
            .iter()
            .map(|segment| segment.used)
            .collect()
    }

    #[test]
    fn two_writers_fill_their_own_segments_then_the_least_full_then_evict_pool_wide_lru() {
        let pool = SharedTierPool::shared();
        let mut a = member(&pool, TierWrites::Evictions, None);
        let mut b = member(&pool, TierWrites::Evictions, None);
        attach(&pool, vec![0, 0]);
        assert_eq!(pool.borrow().dram.as_ref().unwrap().capacity, 2_000);

        a.take_hbm_eviction(leaving(1, 600), Time::ZERO);
        b.take_hbm_eviction(leaving(2, 300), Time::ZERO);
        assert_eq!(
            segment_of(&pool, 1),
            Some(0),
            "a writer's own segment first"
        );
        assert_eq!(segment_of(&pool, 2), Some(1));
        // A's segment has 400 left: 500 more goes to the least full, B's.
        a.take_hbm_eviction(leaving(3, 500), Time::ZERO);
        assert_eq!(segment_of(&pool, 3), Some(1));
        assert_eq!(segment_used(&pool), [600, 800]);
        // 700 fits nowhere: the pool's LRU entry (session 1, A's) goes first,
        // and the write lands in A's own segment it freed.
        a.take_hbm_eviction(leaving(4, 700), Time::ZERO);
        assert_eq!(segment_of(&pool, 1), None);
        assert_eq!(segment_of(&pool, 4), Some(0));
        // B now needs 900: LRU is session 2 (B's), then 3 (in B's segment).
        b.take_hbm_eviction(leaving(5, 900), Time::ZERO);
        assert_eq!(segment_of(&pool, 2), None);
        assert_eq!(segment_of(&pool, 3), None);
        assert_eq!(segment_of(&pool, 5), Some(1));
        assert_eq!(segment_used(&pool), [700, 900]);
        // One index: either member sees every session.
        assert_eq!(a.lookup(5, 900).map(|hit| hit.tokens), Some(900));
        assert_eq!(b.lookup(4, 700).map(|hit| hit.tokens), Some(700));
        let evicted = b.counters(0).evicted_entries;
        assert_eq!(evicted, 3, "the pool's counters are every member's");
        // Each member reports its own segment, so the reports sum to the
        // pool once: session 1 left A's segment, 2 and 3 left B's.
        let (ra, rb) = (a.report(0, 0, 0), b.report(0, 0, 0));
        assert_eq!((ra.capacity_units, rb.capacity_units), (1_000, 1_000));
        assert_eq!((ra.used_units, rb.used_units), (700, 900));
        assert_eq!(
            (ra.counters.evicted_entries, rb.counters.evicted_entries),
            (1, 2)
        );
        assert_eq!(
            ra.counters.stored_entries + rb.counters.stored_entries,
            b.counters(0).stored_entries
        );
        assert_eq!(rb.shared_pool.map(|segment| segment.member), Some(1));
    }

    #[test]
    fn an_evicted_entry_demotes_to_its_segment_owners_ssd() {
        let pool = SharedTierPool::shared();
        let mut a = member(&pool, TierWrites::Evictions, Some(TierWrites::Evictions));
        let mut b = member(&pool, TierWrites::Evictions, Some(TierWrites::Evictions));
        attach(&pool, vec![0, 0]);
        a.record_events();
        b.record_events();
        b.take_hbm_eviction(leaving(1, 900), Time::ZERO);
        a.take_hbm_eviction(leaving(2, 900), Time::ZERO);
        // A third context from A: A's segment is full, B's too; the LRU,
        // session 1 in B's segment, leaves for B's SSD.
        a.take_hbm_eviction(leaving(3, 900), Time::ZERO);
        assert_eq!(segment_of(&pool, 1), None);
        assert_eq!(segment_of(&pool, 3), Some(1));
        let pool_ref = pool.borrow();
        assert!(pool_ref.members[1]
            .ssd
            .as_ref()
            .unwrap()
            .entries
            .contains_key(&1));
        assert!(!pool_ref.members[0]
            .ssd
            .as_ref()
            .unwrap()
            .entries
            .contains_key(&1));
        drop(pool_ref);
        // B's chain finds it in its SSD; A's does not.
        assert_eq!(
            b.lookup(1, 900).map(|hit| (hit.tier, hit.tokens)),
            Some((1, 900))
        );
        assert_eq!(a.lookup(1, 900), None);
        // The demotion is in B's event stream though A's write caused it.
        let b_events = b.take_events();
        assert!(b_events
            .iter()
            .any(|event| event.tier == 1 && event.session_id == 1));
    }

    #[test]
    fn an_exclusive_pool_moves_a_read_out_an_inclusive_one_keeps_it() {
        for (writes, kept) in [
            (TierWrites::EvictionsExclusive, false),
            (TierWrites::EveryContext, true),
        ] {
            let pool = SharedTierPool::shared();
            let mut a = member(&pool, writes, None);
            let mut b = member(&pool, writes, None);
            attach(&pool, vec![0, 0]);
            match writes {
                TierWrites::EveryContext => a.store_round(1, round(500), Time::ZERO),
                _ => a.take_hbm_eviction(leaving(1, 500), Time::ZERO),
            }
            let hit = b.lookup(1, 500).expect("B hits A's context in the pool");
            b.read(1, hit, 0, Time::ZERO);
            assert_eq!(segment_of(&pool, 1).is_some(), kept, "{writes:?}");
            assert_eq!(a.lookup(1, 500).is_some(), kept, "{writes:?}");
        }
    }

    #[test]
    fn a_read_on_the_segments_node_uses_the_host_link_and_across_nodes_the_fabric() {
        let pool = SharedTierPool::shared();
        let mut a = member(&pool, TierWrites::Evictions, None);
        let mut b = member(&pool, TierWrites::Evictions, None);
        let mut c = member(&pool, TierWrites::Evictions, None);
        // A and B share node 0; C is on node 1.
        attach(&pool, vec![0, 0, 1]);
        a.take_hbm_eviction(leaving(1, 500), Time::ZERO);
        assert_eq!(segment_of(&pool, 1), Some(0));
        // B, same node: 500 tokens of 1000 B at 1 GB/s on its own channel.
        let hit = b.lookup(1, 500).unwrap();
        let read = b.read(1, hit, 0, Time::ZERO);
        assert_eq!(read.ready, Time::from_ms(0.5));
        assert_eq!(pool.borrow().channel_free(1), Time::from_ms(0.5));
        // C, another node: 5e5 B on the 0.1 GB/s fabric; C's host link idle.
        let hit = c.lookup(1, 500).unwrap();
        let read = c.read(1, hit, 0, Time::ZERO);
        assert_eq!(read.ready, Time::from_ms(5.0));
        assert_eq!(pool.borrow().channel_free(2), Time::ZERO);
    }

    #[test]
    fn a_write_into_another_nodes_segment_is_readable_when_it_lands() {
        let pool = SharedTierPool::shared();
        let mut a = member(&pool, TierWrites::Evictions, None);
        let mut b = member(&pool, TierWrites::Evictions, None);
        attach(&pool, vec![0, 1]);
        a.take_hbm_eviction(leaving(1, 900), Time::ZERO);
        // A's segment is full: 500 tokens go to B's, over the fabric (5 ms).
        a.take_hbm_eviction(leaving(2, 500), Time::ZERO);
        assert_eq!(segment_of(&pool, 2), Some(1));
        // B reads it locally, but not before it is in place.
        let hit = b.lookup(2, 500).unwrap();
        let read = b.read(2, hit, 0, Time::ZERO);
        assert_eq!(read.ready, Time::from_ms(5.5));
    }

    #[test]
    fn a_decode_put_lands_priced_and_supersedes_shorter_copies_pool_wide() {
        let pool = SharedTierPool::shared();
        let mut a = member(
            &pool,
            TierWrites::EvictionsExclusive,
            Some(TierWrites::Evictions),
        );
        let mut b = member(
            &pool,
            TierWrites::EvictionsExclusive,
            Some(TierWrites::Evictions),
        );
        let cluster = attach(&pool, vec![0, 0, 0]);
        // A one-GPU decode rank on node 0 (GPU 2, the third domain entry).
        let decode = {
            let mut cluster = cluster.borrow_mut();
            let base = cluster.allocate(1, 0, 1, "test-gpu", "decode");
            cluster.register_comm_group(base, 1, "decode", 0)
        };
        // Session 7's round 1 sits in the pool, and an older context in B's SSD.
        a.take_hbm_eviction(leaving(7, 300), Time::ZERO);
        b.seed(7, at(200), Time::ZERO);
        assert!(pool.borrow().members[1]
            .ssd
            .as_ref()
            .unwrap()
            .entries
            .contains_key(&7));
        // The decode writes round 2 (600 tokens) through A: one stage, one
        // GPU, 6e5 B at 1 GB/s on its host link.
        let ready = a.put_round(7, round(600), decode, Time::from_ms(1.0));
        assert_eq!(ready, Some(Time::from_ms(1.6)));
        // A second put from the same rank queues behind it.
        let ready = a.put_round(8, round(100), decode, Time::from_ms(1.0));
        assert_eq!(ready, Some(Time::from_ms(1.7)));
        a.invalidate_older(7, 600);
        assert_eq!(
            pool.borrow().dram.as_ref().unwrap().entries[&7].tokens(),
            600,
            "the round itself stays"
        );
        assert!(
            !pool.borrow().members[1]
                .ssd
                .as_ref()
                .unwrap()
                .entries
                .contains_key(&7),
            "B's shorter SSD copy is gone though A invalidated"
        );
        // B reads round 2 from the pool no earlier than it landed.
        let hit = b.lookup(7, 600).unwrap();
        assert_eq!((hit.tier, hit.tokens), (0, 600));
        assert_eq!(b.read(7, hit, 0, Time::ZERO).ready, Time::from_ms(2.2));
        // Larger than any segment: nothing is written.
        assert_eq!(a.put_round(9, round(5_000), decode, Time::ZERO), None);
    }

    #[test]
    fn the_router_sees_a_hit_on_its_segments_node() {
        let pool = SharedTierPool::shared();
        let mut a = member(&pool, TierWrites::Evictions, None);
        let _b = member(&pool, TierWrites::Evictions, None);
        attach(&pool, vec![0, 1]);
        a.take_hbm_eviction(leaving(1, 500), Time::ZERO);
        let pool = pool.borrow();
        assert_eq!(pool.hit_node(1, 500), Some(Some(0)));
        assert_eq!(pool.hit_node(1, 400), None, "resumes at its end only");
        assert_eq!(pool.hit_node(2, 500), None);
        assert_eq!(
            (pool.member_node(0), pool.member_node(1)),
            (Some(0), Some(1))
        );
    }
}
