//! `GpuCluster` — the unified GPU registry **and** inter-worker transfer timing
//! oracle (L5 / `doc/detailed_design/L5.md`).
//!
//! Two roles folded into one object:
//!   1. **Registry** — flat `gpus: Vec<GpuInfo>` indexed by run-level GPU id
//!      (0..N). Workers self-register their owned block at construction via
//!      [`GpuCluster::allocate`]; the resulting list is what L7 serializes into
//!      `raw/run_meta.json` (the reporting subset is the `gpus` field; `groups`
//!      / `cost` are `#[serde(skip)]`).
//!   2. **Timing oracle** — the transfers in flight, priced by a [`CostSource`]
//!      (profiled `p2p_inter` kernel or analytic bandwidth) and sharing the
//!      comm groups' links. Compute is NOT modeled here (it lives in each
//!      worker's iteration FSM via `start_iter → compute_end`).
//!
//! Transfers that share a link share its bandwidth max-min fairly
//! (`gpu_cluster/flow_engine.rs`), so a transfer's landing moves when others
//! start or end. A `submit_*` call therefore returns a [`TransferId`], not a
//! time: the caller polls [`GpuCluster::landed`] and may sleep until
//! [`GpuCluster::earliest_landing`].
//!
//! Why per-group state (not per-GPU): the members of a comm group always sync,
//! so a group's links fill and drain together. Workers register their group
//! once at construction ([`GpuCluster::register_comm_group`]) and receive a
//! `u16` id that flows through `PrefillDone` / `Handoff` / `TransferPlan` — no
//! `(base, count)` plumbing anymore.
//!
//! Why merge registry + timing: the two grow together as workers come online.
//! Keeping them apart forced a two-phase "build inventory first, then build
//! cluster from its size" dance; folding them lets the flow build one
//! `Rc<RefCell<GpuCluster>>` up front, thread it through controller → factory →
//! worker, and have every worker `allocate` (+ register its group) itself.
//!
//! A PD prefill→decode KV handoff is a transfer from a sender comm group to a
//! receiver comm group. Each side's aggregated bandwidth scales with its own
//! link count, so a higher attention-TP / head-parallel degree on a side makes
//! that side faster, and the slower (fewer-link) side bounds the transfer.
//!
//! Per-link cost comes from a [`CostSource`]: production holds the `p2p_inter` L1
//! kernel and reads its profiled inter-node send/recv-vs-message-size curve via
//! `eval` (a pipeline-parallel deployment, whose stages share one NVLink domain,
//! holds the `p2p_intra` kernel instead); tests hold an analytic per-link bandwidth. The enum is the test seam —
//! the kernel can't be built without a perf-api bridge + `profile.db` rows, so the
//! cluster's contention-logic unit tests use the analytic variant instead.
//!
//! Fabric awareness (opt-in): every GPU carries an NVLink-domain id
//! (`GpuInfo::nvl_domain`, see [`NvlPlacement`]), and a comm group lying wholly
//! inside one domain records it. A cluster built from a single [`CostSource`]
//! ([`TransferCost::Uniform`]) prices every (src, dst) pair with that source —
//! the behavior PD (`p2p_inter` over infiniband), PP (`p2p_intra`) and AFD
//! deployments rely on. A [`TransferCost::ByDomain`] cluster instead picks the
//! source per pair: both groups inside the same domain → the intra (NVLink)
//! curve; otherwise → the inter curve, whose fabric is the one the inter kernel
//! was built for, with each side's links capped by the NICs of the domains it
//! spans. A deployment that fits one domain builds no inter curve
//! ([`ClusterNetwork::within_domain`]). Each `gpu_cluster` log row records the
//! chosen source's fabric. A group has separate send/recv ports for the
//! two hops: its NVLink ports and its NICs are different engines, so an
//! inter-node KV pull does not delay the same GPUs' NVLink traffic (a
//! pipeline's stage activations). With one NIC per GPU (the default; B200 and
//! H200 nodes carry one 400G CX-7 per GPU) a group's inter links are its own
//! GPUs' NICs, so per-group NIC state is per-GPU NIC state.
//!
//! Rail-balanced PD hand-offs ([`PdTransfer`], config `network.pd_transfer`):
//! a pipeline's stage slices crossing into a decode rank in another domain
//! spread over the decode replica's ranks' NICs and meet on the owner over
//! NVLink ([`GpuCluster::submit_kv_pull`]); the write-back is the reverse
//! ([`GpuCluster::submit_kv_writeback`]).
//!
//! Inter-node proxy: a GPU type with no measured `p2p_inter` rows can price
//! its inter-domain link on another GPU's measured curve
//! ([`ClusterNetwork::profiled`]'s `inter_gpu`, config
//! `network.inter_profile_gpu`). It is explicit, never a silent rename: the
//! source is [`CostSource::ProxyKernel`] and its log rows read
//! `<fabric>@<proxy gpu>`.
//!
//! Send/recv coupling: a transfer moves at one speed on both sides. The side
//! with fewer links bounds it, and the other side's links carry only what that
//! speed needs, leaving the rest to other transfers. A gather or scatter is one
//! such flow over all its groups, so alone it takes the latency once plus the
//! slowest side's link time. The whole object is shared (`Rc<RefCell<>>`, like
//! `SharedRequests`) across the PD pools because a transfer touches GPUs owned
//! by two different workers/pools.

mod flow_engine;

use std::cell::{OnceCell, RefCell};
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

use anyhow::Context;
use serde::Serialize;

use common::{Fabric, Time};
use crate::log::{GpuClusterEntry, NetworkLogger};
use kernel::kernels::{
    P2pInterKernel, P2pInterKernelConfig, P2pInterKernelInput, P2pIntraKernel,
    P2pIntraKernelConfig, P2pIntraKernelInput,
};
use kernel::PerfApiBridge;
use crate::worker::kv::{KvAccounting, KvCacheReport, KvOverhead, SharedTiersReports};

use flow_engine::{FlowEngine, FlowId, FlowSpec};

/// One physical GPU and who owns it. The cluster's `gpus` field is a flat list
/// of these (the reporting / `run_meta.json` subset); `pool` + `worker_id` make
/// the worker→gpu and pool→gpu groupings derivable without a second table.
///
/// `pool_tag` is the worker pool's role literal (e.g. `attn` / `ffn` / `prefill`),
/// stamped on every GPU at [`allocate`](GpuCluster::allocate) regardless of whether
/// the owning worker holds a KV pool or a comm group. It is the authoritative source
/// `run_meta.json` uses for each worker row's tag, so downstream consumers never have
/// to reverse-recover a non-KV worker's role through `comm_groups`.
#[derive(Clone, Debug, Serialize)]
pub struct GpuInfo {
    pub id: u16,
    pub name: String,
    pub pool: u16,
    pub worker_id: u16,
    pub pool_tag: String,
    /// NVLink domain (node, or NVL72 rack) this GPU sits in, from the cluster's
    /// [`NvlPlacement`]. Only a [`TransferCost::ByDomain`] cluster reads it.
    pub nvl_domain: u16,
}

/// Where a transfer's per-link time comes from. `Kernel` is the profiled
/// inter-node p2p curve (production); `IntraKernel` is the profiled NVLink p2p
/// curve, for endpoints inside one NVLink domain (pipeline stages); `Analytic` is
/// a constant per-link bandwidth (`bytes_per_ms`) used as the unit-test seam / a
/// bridge-free fallback.
pub enum CostSource {
    Kernel(P2pInterKernel),
    /// The profiled inter-node p2p curve of ANOTHER GPU type, standing in for
    /// a GPU whose inter-node link was never measured (`network.inter_profile_gpu`).
    /// Priced exactly as [`CostSource::Kernel`]; the transfer log's `fabric`
    /// column reads `<fabric>@<proxy gpu>` (e.g. `infiniband@NVIDIA H200`) so
    /// every proxied row says where its curve came from.
    ProxyKernel {
        kernel: P2pInterKernel,
        /// `<fabric>@<gpu_name>`, built once (leaked: one per cluster build).
        label: &'static str,
    },
    IntraKernel(P2pIntraKernel),
    /// `fabric` only labels the `gpu_cluster` log row (`analytic` when `None`).
    Analytic {
        bytes_per_ms: f64,
        fabric: Option<Fabric>,
    },
    /// A measured-like curve, `bytes -> ms`, with a latency floor.
    #[cfg(test)]
    Curve(fn(u64) -> f64),
}

impl CostSource {
    /// Analytic source from a per-link bandwidth in GB/s (`1 GB/s = 1e6 bytes/ms`).
    pub fn analytic(gbps: f64) -> Self {
        CostSource::Analytic {
            bytes_per_ms: (gbps * 1e6).max(f64::MIN_POSITIVE),
            fabric: None,
        }
    }

    /// [`analytic`](Self::analytic), labelled as `fabric` in the transfer log.
    pub fn analytic_on(gbps: f64, fabric: Fabric) -> Self {
        CostSource::Analytic {
            bytes_per_ms: (gbps * 1e6).max(f64::MIN_POSITIVE),
            fabric: Some(fabric),
        }
    }

    /// The fabric this source prices, as the `gpu_cluster` log's `fabric` column
    /// records it: the profiled kernel's configured fabric, or `analytic`.
    fn fabric_label(&self) -> &'static str {
        match self {
            CostSource::Kernel(k) => k.config.fabric.as_str(),
            CostSource::ProxyKernel { label, .. } => label,
            CostSource::IntraKernel(k) => k.config.fabric.as_str(),
            CostSource::Analytic { fabric, .. } => fabric.map_or("analytic", Fabric::as_str),
            #[cfg(test)]
            CostSource::Curve(_) => "curve",
        }
    }

    /// Time for one link to carry `message_size_bytes`.
    fn link_time(&self, message_size_bytes: u64) -> Time {
        match self {
            CostSource::Kernel(k) | CostSource::ProxyKernel { kernel: k, .. } => {
                let leaf = k.eval(&P2pInterKernelInput { message_size_bytes });
                Time::from_ms(leaf.m.time_ms.max(0.0) as f64)
            }
            CostSource::IntraKernel(k) => {
                let leaf = k.eval(&P2pIntraKernelInput { message_size_bytes });
                Time::from_ms(leaf.m.time_ms.max(0.0) as f64)
            }
            CostSource::Analytic { bytes_per_ms, .. } => {
                Time::from_ms(message_size_bytes as f64 / bytes_per_ms)
            }
            #[cfg(test)]
            CostSource::Curve(time_ms) => Time::from_ms(time_ms(message_size_bytes)),
        }
    }

    /// One-time per-link **latency** (α): the p2p curve's y-intercept — the cost
    /// of an ~empty transfer, all setup/propagation, no bytes. Extrapolated
    /// linearly to 0 bytes from the two smallest profiled sweep points (both deep
    /// in the latency-bound floor, so the extrapolation is ≈ the floor value):
    /// `α = 2·t(b0) − t(2·b0)`. `Analytic` is a pure bandwidth line with no floor
    /// (α = 0). A transfer pays it once, after its bytes, and it occupies no link.
    fn latency(&self) -> Time {
        match self {
            CostSource::Analytic { .. } => Time::ZERO,
            _ => {
                // 2^10 = the p2p sweep floor (see p2p_inter.rs / p2p_intra.rs
                // sweep_grid).
                let b0 = 1024u64;
                let t0 = self.link_time(b0).as_ms();
                let t1 = self.link_time(2 * b0).as_ms();
                Time::from_ms((2.0 * t0 - t1).max(0.0))
            }
        }
    }
}

/// Which per-link cost prices each (src group, dst group) pair.
pub enum TransferCost {
    /// One source for every pair, wherever the endpoints sit. Every existing
    /// deployment builds this (via `From<CostSource>`), so its transfers cost
    /// exactly what they did before domains existed.
    Uniform(CostSource),
    /// Per-pair choice by NVLink domain: `intra` when both groups lie inside the
    /// same domain, `inter` otherwise (a group spanning several domains, or one
    /// whose GPUs were never allocated, counts as off-domain). The inter fabric
    /// is the one the `inter` kernel was built for.
    ByDomain {
        intra: CostSource,
        /// `None` when the deployment's GPUs all sit in one domain, so no pair
        /// crosses one (a transfer that does panics).
        inter: Option<CostSource>,
        /// NICs per NVLink domain for inter-domain traffic. A side's inter link
        /// count is `min(count, nics_per_domain × domains the group spans)`.
        /// `None` = one NIC per GPU (the link count is the group's GPU count).
        nics_per_domain: Option<u16>,
    },
}

impl TransferCost {
    fn source(&self, hop: Hop) -> &CostSource {
        match (self, hop) {
            (TransferCost::Uniform(c), _) => c,
            (TransferCost::ByDomain { intra, .. }, Hop::Intra) => intra,
            (TransferCost::ByDomain { inter, .. }, Hop::Inter) => inter.as_ref().expect(
                "an inter-domain transfer on a cluster built for one NVLink domain \
                 (ClusterNetwork::within_domain)",
            ),
        }
    }
}

/// A submitted transfer, until [`GpuCluster::landed`] reports it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TransferId(u32);

/// One flow's groups and bytes.
#[derive(Clone, Debug)]
enum Leg {
    Transfer {
        send_gid: u16,
        recv_gid: u16,
        bytes: u64,
    },
    Gather {
        sources: Vec<(u16, u64)>,
        recv_gid: u16,
    },
    Scatter {
        send_gid: u16,
        destinations: Vec<(u16, u64)>,
    },
}

/// An engine flow: the transfer it belongs to, what it logs when it lands, and
/// the legs that start then.
struct FlowRecord {
    transfer: TransferId,
    submitted: Time,
    solo: Time,
    kind: &'static str,
    tag: String,
    /// `(send_gid, recv_gid, bytes, fabric)` per log row; empty without a log.
    rows: Vec<(u16, u16, u64, &'static str)>,
    then: Vec<(Leg, String)>,
}

/// A transfer's flows still moving, and its latest landing so far.
struct TransferState {
    open: Vec<FlowId>,
    landed: Time,
}

/// One priced leg, before it is submitted to the engine.
struct PricedLeg {
    latency: Time,
    work: Time,
    ports: Vec<(u32, Time)>,
    rows: Vec<(u16, u16, u64, &'static str)>,
}

#[derive(Clone, Copy)]
enum Direction {
    Send,
    Recv,
}

/// The engine's port for one direction of a group's links on `hop`: its NVLink
/// ports (`Intra`) and its NICs (`Inter`) are separate engines, so an
/// inter-node pull does not slow the group's NVLink traffic.
fn port(gid: u16, hop: Hop, direction: Direction) -> u32 {
    u32::from(gid) * 4 + hop as u32 * 2 + direction as u32
}

/// Load `port` by `load` more, at most `work`: a group listed twice in one
/// gather keeps the gather's uncontended time.
fn add_load(ports: &mut Vec<(u32, Time)>, port: u32, load: Time, work: Time) {
    match ports.iter_mut().find(|(other, _)| *other == port) {
        Some((_, total)) => *total = (*total + load).min(work),
        None => ports.push((port, load.min(work))),
    }
}

/// Which side of the domain boundary a transfer runs on. A uniform cluster
/// routes everything as `Intra` (its one source answers both).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Hop {
    Intra,
    Inter,
}

/// How GPU ids map to NVLink domains.
#[derive(Clone, Debug, Default)]
pub enum NvlPlacement {
    /// Fill domains in allocation order: a GPU joins the current domain until it
    /// holds the GPU type's `nvl_domain_size` (`gpu/spec.json`; 1 when the
    /// catalog has none) or the GPU type changes, then the next domain opens. For
    /// one GPU type this is `domain = id / nvl_domain_size`.
    #[default]
    Packed,
    /// The domain of each global GPU id, indexed by id. Must cover every GPU the
    /// deployment allocates.
    Explicit(Vec<u16>),
}

/// How a PD hand-off pull (`pd_kv_pull`) and write-back (`pd_kv_writeback`)
/// between a pipeline's stages and a decode rank cross NVLink domains
/// (`network.pd_transfer`). Only a [`TransferCost::ByDomain`] cluster with one
/// NIC per GPU (no `nics_per_domain`) and a slice that actually crosses a
/// domain reads it; every other transfer is priced the same either way.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PdTransfer {
    /// Each stage's slice crosses the inter fabric on its own rail: stage `i`
    /// to the decode replica's rank `i mod D` (each over its own NIC), then an
    /// NVLink hop between that rank and the owner rank. The write-back runs it
    /// in reverse. See [`GpuCluster::submit_kv_pull`].
    #[default]
    RailBalanced,
    /// Every slice goes straight between its stage and the owner rank, so the
    /// stages share the owner's NIC.
    Owner,
}

pub const PD_TRANSFER_CHOICES: [&str; 2] = ["rail-balanced", "owner"];

/// Everything the cluster needs to price transfers: the cost per pair and where
/// each GPU sits. `GpuCluster::new(cost_source)` keeps the single-source
/// behavior; a deployment opts into fabric-aware pricing by passing
/// [`ClusterNetwork::by_domain`] (or [`ClusterNetwork::profiled`]).
pub struct ClusterNetwork {
    pub cost: TransferCost,
    pub placement: NvlPlacement,
    pub pd_transfer: PdTransfer,
}

impl From<CostSource> for ClusterNetwork {
    fn from(cost: CostSource) -> Self {
        Self {
            cost: TransferCost::Uniform(cost),
            placement: NvlPlacement::Packed,
            pd_transfer: PdTransfer::default(),
        }
    }
}

impl ClusterNetwork {
    /// Fabric-aware pricing: `intra` inside one NVLink domain, `inter` across
    /// domains, one NIC per GPU, packed placement.
    pub fn by_domain(intra: CostSource, inter: CostSource) -> Self {
        Self {
            cost: TransferCost::ByDomain {
                intra,
                inter: Some(inter),
                nics_per_domain: None,
            },
            placement: NvlPlacement::Packed,
            pd_transfer: PdTransfer::default(),
        }
    }

    /// Fabric-aware pricing for a deployment that fits one NVLink domain:
    /// `intra` for every pair, and no inter curve to build (a GPU type may have
    /// none profiled). A transfer between two domains panics.
    pub fn within_domain(intra: CostSource) -> Self {
        Self {
            cost: TransferCost::ByDomain {
                intra,
                inter: None,
                nics_per_domain: None,
            },
            placement: NvlPlacement::Packed,
            pd_transfer: PdTransfer::default(),
        }
    }

    /// The profiled pair for `gpu_name`: the NVLink `p2p_intra` curve and the
    /// `p2p_inter` curve over `inter_fabric` (infiniband for today's PD), both on
    /// the `nccl` backend, under one kernel `name`.
    ///
    /// `inter_gpu` names the GPU type whose measured `p2p_inter` rows price the
    /// inter-domain link. `None` (or `gpu_name` itself) is the deployment's own
    /// GPU; another name is an explicit proxy (a GPU type whose nodes carry the
    /// same NICs but whose inter-node link was never measured), priced on that
    /// GPU's curve and labelled `<fabric>@<inter_gpu>` in the transfer log. The
    /// NVLink curve is always `gpu_name`'s.
    ///
    /// `max_intra_bytes`: the largest known message on one NVLink link, measured
    /// as its own point when the curve's ladder stops short of it.
    pub fn profiled(
        name: &str,
        gpu_name: &str,
        inter_fabric: Fabric,
        inter_gpu: Option<&str>,
        max_intra_bytes: Option<u64>,
        bridge: &PerfApiBridge,
    ) -> anyhow::Result<Self> {
        let intra = Self::profiled_intra(name, gpu_name, max_intra_bytes, bridge)?;
        let proxy = inter_gpu.filter(|proxy| *proxy != gpu_name);
        let curve_gpu = proxy.unwrap_or(gpu_name);
        let inter = P2pInterKernel::build(
            name.to_string(),
            P2pInterKernelConfig {
                backends: vec!["nccl"],
                gpu_name: curve_gpu.to_string(),
                fabric: inter_fabric,
            },
            bridge,
        )
        .with_context(|| format!("building p2p_inter kernel {name} on {curve_gpu}"))?;
        let inter = match proxy {
            None => CostSource::Kernel(inter),
            Some(proxy) => CostSource::ProxyKernel {
                kernel: inter,
                label: Box::leak(format!("{}@{proxy}", inter_fabric.as_str()).into_boxed_str()),
            },
        };
        Ok(Self::by_domain(intra, inter))
    }

    /// [`Self::within_domain`] on the profiled NVLink `p2p_intra` curve.
    pub fn profiled_within_domain(
        name: &str,
        gpu_name: &str,
        max_intra_bytes: Option<u64>,
        bridge: &PerfApiBridge,
    ) -> anyhow::Result<Self> {
        Ok(Self::within_domain(Self::profiled_intra(
            name,
            gpu_name,
            max_intra_bytes,
            bridge,
        )?))
    }

    fn profiled_intra(
        name: &str,
        gpu_name: &str,
        max_message_bytes: Option<u64>,
        bridge: &PerfApiBridge,
    ) -> anyhow::Result<CostSource> {
        let intra = P2pIntraKernel::build(
            name.to_string(),
            P2pIntraKernelConfig {
                backends: vec!["nccl"],
                gpu_name: gpu_name.to_string(),
                fabric: Fabric::Nvlink,
                max_message_bytes,
            },
            bridge,
        )
        .with_context(|| format!("building p2p_intra kernel {name} on {gpu_name}"))?;
        Ok(CostSource::IntraKernel(intra))
    }

    /// Cap inter-domain links at `nics` per domain (no effect on a uniform cost).
    pub fn with_nics_per_domain(mut self, nics: u16) -> Self {
        if let TransferCost::ByDomain {
            nics_per_domain, ..
        } = &mut self.cost
        {
            *nics_per_domain = Some(nics.max(1));
        }
        self
    }

    /// Replace the default packed placement.
    pub fn with_placement(mut self, placement: NvlPlacement) -> Self {
        self.placement = placement;
        self
    }

    /// Replace the default rail-balanced PD transfer routing.
    pub fn with_pd_transfer(mut self, pd_transfer: PdTransfer) -> Self {
        self.pd_transfer = pd_transfer;
        self
    }
}

/// The packed placement's cursor: the open domain, how many GPUs it holds, its
/// capacity, and the GPU type filling it.
#[derive(Default)]
struct PackCursor {
    domain: u16,
    fill: u32,
    size: u32,
    gpu_name: String,
}

/// One NCCL-style communication group: the contiguous block of GPU ids whose
/// streams move data as a unit (an attention-shard set for a PD worker, an
/// all-to-all group elsewhere). Each group has a send and a receive port per
/// [`Hop`] ([`port`]), so one register-once group covers both directions a
/// worker may operate in.
#[derive(Clone, Copy, Debug)]
struct CommGroup {
    /// First GPU id in this group; members are the contiguous block
    /// `[base, base+count)`. Exported (with `count`) via
    /// [`comm_groups`](GpuCluster::comm_groups) into `run_meta.json`.
    base: u16,
    /// Number of GPUs = link count for aggregate-bandwidth math.
    count: u16,
    /// The worker that owns this group, supplied at registration. Lets
    /// `submit_transfer` resolve *both* endpoints of a transfer (sender = the
    /// `send_gid` group's owner, receiver = the `recv_gid` group's) into the
    /// `gpu_cluster` log without any caller-side identity plumbing. `pool_tag` is
    /// a worker pool literal (`&'static str`); the pair keys the same `(pool_tag,
    /// worker_id)` space `cost_log` uses, so the trace overlays a transfer onto
    /// the receiving worker's row.
    owner_pool_tag: &'static str,
    owner_worker_id: u16,
    /// The NVLink domain holding every member, or `None` when the members span
    /// several domains or were never allocated.
    nvl_domain: Option<u16>,
    /// Distinct NVLink domains the members span (0 when never allocated); bounds
    /// the NICs an inter-domain transfer can use.
    nvl_domains: u16,
}

/// One KV pool's static facts, as `run_meta.json` records them. The
/// `kv_snapshot` series counts KV in this pool's units; `bytes_per_unit` turns
/// them into bytes. `report` is the pool's whole capacity breakdown, as
/// `kv_cache.json` records it; the groups of one worker share it.
#[derive(Clone, Debug)]
pub struct KvPoolFacts {
    pub capacity_units: u64,
    pub bytes_per_unit: u64,
    pub kv_overhead: KvOverhead,
    pub report: Arc<KvCacheReport>,
    /// Each partition's host tiers at the end of the run, left by the worker's
    /// KV store when it is dropped; empty until then, and without tiers.
    pub tiers: SharedTiersReports,
}

impl KvPoolFacts {
    /// `max_model_len` only sizes the report's concurrency.
    pub(crate) fn of(accounting: &KvAccounting, max_model_len: Option<u32>) -> Self {
        Self {
            capacity_units: accounting.capacity_units(),
            bytes_per_unit: accounting.bytes_per_unit(),
            kv_overhead: accounting.overhead(),
            report: Arc::new(crate::worker::kv::kv_cache_report(accounting, max_model_len)),
            tiers: SharedTiersReports::default(),
        }
    }
}

#[derive(Serialize)]
pub struct GpuCluster {
    /// Flat per-GPU registry, indexed by global GPU id (dense `0..num_gpus`).
    /// This is the **reporting** subset — the only field L7 serializes into
    /// `raw/run_meta.json` (the other two are runtime state).
    pub gpus: Vec<GpuInfo>,
    /// Comm groups registered by workers via [`register_comm_group`]. Indexed
    /// by the `u16` id returned at registration time.
    #[serde(skip)]
    groups: Vec<CommGroup>,
    /// Per-link transfer cost per (src, dst) pair (see [`TransferCost`]).
    #[serde(skip)]
    cost: TransferCost,
    /// One-time per-link latency α of the intra / inter source (equal for a
    /// uniform cost), evaluated on a hop's first transfer and kept: α is a pure
    /// function of the fixed curve. Lazy because a dry-run build constructs the
    /// cluster before any kernel cache exists.
    #[serde(skip)]
    latency: [OnceCell<Time>; 2],
    /// How GPU ids map to NVLink domains, and the packed placement's cursor.
    #[serde(skip)]
    placement: NvlPlacement,
    #[serde(skip)]
    pack: PackCursor,
    /// PD hand-off routing across NVLink domains (see [`PdTransfer`]).
    #[serde(skip)]
    pd_transfer: PdTransfer,
    /// Each group's rail peers ([`Self::rail_peers`]), filled on first use:
    /// every group is registered before the first transfer.
    #[serde(skip)]
    rail_peers: Vec<Option<Rc<[u16]>>>,
    /// The bandwidth sharing between the transfers in flight.
    #[serde(skip)]
    engine: FlowEngine,
    /// What each engine flow is for, by its id.
    #[serde(skip)]
    flows: Vec<Option<FlowRecord>>,
    /// Submitted transfers not taken by [`Self::landed`] yet, by [`TransferId`].
    #[serde(skip)]
    transfers: Vec<Option<TransferState>>,
    #[serde(skip)]
    free_transfers: Vec<u32>,
    /// The `gpu_cluster` stream writer, attached once a log dir is available
    /// ([`attach_logger`](GpuCluster::attach_logger)). `None` for tests and
    /// no-log runs — `submit_transfer` then records nothing. One writer for the
    /// whole run (the cluster is the single shared transfer oracle).
    #[serde(skip)]
    logger: Option<NetworkLogger>,
    /// Per-worker × group KV-pool facts, as
    /// `(pool_tag, pool, worker_id, group_id, facts)`. A static per-run
    /// fact each worker reports at construction via
    /// [`register_kv_pool`](GpuCluster::register_kv_pool) (right after
    /// [`allocate`](GpuCluster::allocate)); L7 folds it into `run_meta.json`'s
    /// per-worker `kv_pools` so the `kv_snapshot` occupancy series need not repeat
    /// the constant. `pool_tag` is carried so `run_meta` stamps the same
    /// `(pool_tag, worker_id, group_id)` key the `kv_snapshot` rows use — an exact
    /// analyzer join even when `worker_id` collides across pools (PD prefill#0 vs
    /// decode#0). `#[serde(skip)]` like the other runtime tables — exported via
    /// [`kv_pools`](GpuCluster::kv_pools), not the derived `Serialize`.
    #[serde(skip)]
    kv_caps: Vec<(&'static str, u16, u16, u16, KvPoolFacts)>,
}

impl GpuCluster {
    /// Build an empty cluster carrying `cost`. Workers append their own GPU
    /// blocks at construction via [`allocate`](GpuCluster::allocate) and their
    /// comm groups via [`register_comm_group`](GpuCluster::register_comm_group);
    /// the cluster starts with zero GPUs and zero groups. A bare [`CostSource`]
    /// prices every pair with that source; a [`ClusterNetwork`] built with
    /// [`ClusterNetwork::by_domain`] prices per pair by NVLink domain.
    pub fn new(network: impl Into<ClusterNetwork>) -> Self {
        let ClusterNetwork {
            cost,
            placement,
            pd_transfer,
        } = network.into();
        Self {
            gpus: Vec::new(),
            groups: Vec::new(),
            cost,
            latency: [OnceCell::new(), OnceCell::new()],
            placement,
            pack: PackCursor::default(),
            pd_transfer,
            rail_peers: Vec::new(),
            engine: FlowEngine::new(),
            flows: Vec::new(),
            transfers: Vec::new(),
            free_transfers: Vec::new(),
            logger: None,
            kv_caps: Vec::new(),
        }
    }

    /// Per-link latency α of `hop`'s cost source, evaluated once.
    fn hop_latency(&self, hop: Hop) -> Time {
        *self.latency[hop as usize].get_or_init(|| self.cost.source(hop).latency())
    }

    /// The NVLink domain of the next GPU, `id`, of type `name`.
    fn place(&mut self, id: u16, name: &str) -> u16 {
        // `id` is the dense next id; the packed cursor follows allocation order.
        match &self.placement {
            NvlPlacement::Explicit(domains) => *domains.get(id as usize).unwrap_or_else(|| {
                panic!(
                    "NvlPlacement::Explicit lists {} GPUs but GPU {id} was allocated",
                    domains.len()
                )
            }),
            NvlPlacement::Packed => {
                let pack = &mut self.pack;
                if pack.fill > 0 && (pack.fill >= pack.size || pack.gpu_name != name) {
                    pack.domain += 1;
                    pack.fill = 0;
                }
                if pack.fill == 0 {
                    pack.size = common::gpu::nvl_domain_size(name)
                        .unwrap_or(1)
                        .max(1);
                    pack.gpu_name = name.to_string();
                }
                pack.fill += 1;
                pack.domain
            }
        }
    }

    /// The (domain, distinct-domain count) of the GPU block `[base, base+count)`:
    /// `(Some(d), 1)` when it lies inside domain `d`, `(None, n)` when it spans `n`
    /// domains, `(None, 0)` when any member was never allocated.
    fn block_domains(&self, base: u16, count: u16) -> (Option<u16>, u16) {
        let end = base as usize + count as usize;
        let Some(block) = self.gpus.get(base as usize..end) else {
            return (None, 0);
        };
        let Some(first) = block.first() else {
            return (None, 0);
        };
        // Ids are contiguous and domains non-decreasing within a packed block,
        // but an explicit placement may interleave, so count distinct values.
        let mut seen: Vec<u16> = block.iter().map(|g| g.nvl_domain).collect();
        seen.sort_unstable();
        seen.dedup();
        let n = seen.len() as u16;
        if n == 1 {
            (Some(first.nvl_domain), 1)
        } else {
            (None, n)
        }
    }

    /// The hop and each side's link count for a transfer from `s` to `r`. A
    /// uniform cost always answers `Intra` (its one source) with the GPU counts.
    fn route(&self, s: &CommGroup, r: &CommGroup) -> (Hop, u16, u16) {
        match &self.cost {
            TransferCost::Uniform(_) => (Hop::Intra, s.count, r.count),
            TransferCost::ByDomain {
                nics_per_domain, ..
            } => {
                if s.nvl_domain.is_some() && s.nvl_domain == r.nvl_domain {
                    return (Hop::Intra, s.count, r.count);
                }
                let links = |g: &CommGroup| match nics_per_domain {
                    Some(nics) if g.nvl_domains > 0 => {
                        g.count.min(nics.saturating_mul(g.nvl_domains))
                    }
                    _ => g.count,
                };
                (Hop::Inter, links(s), links(r))
            }
        }
    }

    /// Attach the `gpu_cluster` log writer for this run, opening
    /// `<log_dir>/raw/gpu_cluster.parquet`. Called by the flow after building the
    /// cluster (PD / AFD) when `cfg.io.log_dir` is set; every subsequent transfer
    /// then records its rows when it lands. A
    /// failed open is logged and left as `None` (transfer timing still runs; only
    /// the log is absent) so a logging problem never aborts the sim.
    pub fn attach_logger(&mut self, log_dir: &Path) {
        match NetworkLogger::open(log_dir) {
            Ok(l) => self.logger = Some(l),
            Err(e) => tracing::warn!("failed to open gpu_cluster log: {e:#}"),
        }
    }

    /// Register `n` contiguous-id GPUs owned by `(pool, worker_id)`, all sharing
    /// `name` and the worker's `pool_tag`, and return the base id of the new block.
    /// Ids continue from the current length, so calling once per worker yields a
    /// dense `0..total` id space across all pools. Every worker calls this exactly
    /// once at construction, so stamping `pool_tag` here is what makes each worker's
    /// role tag reach `run_meta.json` independent of KV / comm-group registration.
    pub fn allocate(
        &mut self,
        pool: u16,
        worker_id: u16,
        n: u16,
        name: &str,
        pool_tag: &str,
    ) -> u16 {
        let base = self.gpus.len() as u16;
        for offset in 0..n {
            let id = base + offset;
            let nvl_domain = self.place(id, name);
            self.gpus.push(GpuInfo {
                id,
                name: name.to_string(),
                pool,
                worker_id,
                pool_tag: pool_tag.to_string(),
                nvl_domain,
            });
        }
        base
    }

    /// Record the KV-pool `facts` of `(pool_tag, pool, worker_id, group_id)` — a
    /// static per-run fact the worker reports at construction, right
    /// after [`allocate`](GpuCluster::allocate). L7 folds these into
    /// `run_meta.json`'s per-worker `kv_pools`, keeping the `kv_snapshot` occupancy
    /// series capacity-free. `pool_tag` is the worker's cost-log pool literal, so
    /// `run_meta` can key capacity by the same `(pool_tag, worker_id, group_id)` the
    /// snapshot rows use. Multi-group workers (HP / PD decode) call once per group.
    pub fn register_kv_pool(
        &mut self,
        pool_tag: &'static str,
        pool: u16,
        worker_id: u16,
        group_id: u16,
        facts: KvPoolFacts,
    ) {
        self.kv_caps
            .push((pool_tag, pool, worker_id, group_id, facts));
    }

    /// Register one comm group covering `[base, base+count)`, owned by worker
    /// `(pool_tag, worker_id)`, and return its id. Workers register their
    /// attn-shard endpoint set once at construction; the returned id is what flows
    /// through `PrefillDone` / `Handoff` / `TransferPlan`. The owner identity is
    /// carried so `submit_transfer` can label both ends of a transfer in the
    /// `gpu_cluster` log — `pool_tag` is the worker's cost-log pool literal.
    pub fn register_comm_group(
        &mut self,
        base: u16,
        count: u16,
        pool_tag: &'static str,
        worker_id: u16,
    ) -> u16 {
        let gid = self.groups.len() as u16;
        let (nvl_domain, nvl_domains) = self.block_domains(base, count);
        self.groups.push(CommGroup {
            base,
            count,
            owner_pool_tag: pool_tag,
            owner_worker_id: worker_id,
            nvl_domain,
            nvl_domains,
        });
        gid
    }

    pub fn num_gpus(&self) -> usize {
        self.gpus.len()
    }

    pub fn num_groups(&self) -> usize {
        self.groups.len()
    }

    /// Registered comm groups as `(gid, base, count, owner_pool_tag,
    /// owner_worker_id)`, `gid` = registration index. Members are the contiguous
    /// GPU block `[base, base+count)`. The one read path for L7 to export the
    /// gid→gpu-set mapping into `run_meta.json` — the internal `groups` table is
    /// `#[serde(skip)]`, so this accessor is how the otherwise-private group
    /// identity leaves the cluster.
    pub fn comm_groups(&self) -> impl Iterator<Item = (u16, u16, u16, &'static str, u16)> + '_ {
        self.groups.iter().enumerate().map(|(gid, g)| {
            (
                gid as u16,
                g.base,
                g.count,
                g.owner_pool_tag,
                g.owner_worker_id,
            )
        })
    }

    /// Registered KV pools as `(pool_tag, pool, worker_id, group_id, facts)`, in
    /// registration order (group-ordered within a worker).
    /// The one read path for L7 to export per-worker `kv_pools` into
    /// `run_meta.json` and the reports into `kv_cache.json` — the internal
    /// `kv_caps` table is `#[serde(skip)]`.
    pub fn kv_pools(
        &self,
    ) -> impl Iterator<Item = (&'static str, u16, u16, u16, &KvPoolFacts)> + '_ {
        self.kv_caps
            .iter()
            .map(|(pool_tag, pool, worker_id, group_id, facts)| {
                (*pool_tag, *pool, *worker_id, *group_id, facts)
            })
    }

    /// Submit `bytes` from `send_gid` to `recv_gid`, starting at `at` (later
    /// than now is fine: it is queued until then). Alone it takes the slower
    /// side's `link_time(bytes / links)`; sharing links, longer. `send_gid` and
    /// `recv_gid` may be the same group.
    ///
    /// `kind` (a stable category literal, e.g. `pd_kv_pull`) and `tag` (a
    /// free-form per-deployment identifier, often `""`) label its
    /// `gpu_cluster` log row, written when it lands.
    pub fn submit_transfer(
        &mut self,
        at: Time,
        send_gid: u16,
        recv_gid: u16,
        bytes: u64,
        kind: &'static str,
        tag: &str,
    ) -> TransferId {
        let leg = Leg::Transfer {
            send_gid,
            recv_gid,
            bytes,
        };
        self.submit_legs(at, kind, vec![(leg, tag.to_string(), Vec::new())])
    }

    /// Submit a **fan-in gather**: every `(send_gid, bytes)` in `sources`
    /// delivers to `recv_gid` as ONE concurrent collective (e.g. the AFD ffn
    /// side pulling each layer's input from all attn workers at once). Alone it
    /// takes the per-link latency once, plus the longer of the slowest sender's
    /// own transmission and the receiver's drain of the aggregate. Every sender
    /// progresses at the collective's pace. A single-source gather takes the
    /// same time as [`Self::submit_transfer`]. It logs one row per source.
    pub fn submit_gather(
        &mut self,
        at: Time,
        sources: &[(u16, u64)],
        recv_gid: u16,
        kind: &'static str,
        tag: &str,
    ) -> TransferId {
        let leg = Leg::Gather {
            sources: sources.to_vec(),
            recv_gid,
        };
        self.submit_legs(at, kind, vec![(leg, tag.to_string(), Vec::new())])
    }

    /// Submit a **fan-out scatter**, the reverse of [`Self::submit_gather`]:
    /// `send_gid` delivers each `(recv_gid, bytes)` slice in `destinations` as
    /// ONE concurrent collective (a PD decode rank writing a session's context
    /// back to a prefill pipeline, each stage receiving its own layers' slice).
    /// It lands when every slice is resident, and logs one row per destination.
    pub fn submit_scatter(
        &mut self,
        at: Time,
        send_gid: u16,
        destinations: &[(u16, u64)],
        kind: &'static str,
        tag: &str,
    ) -> TransferId {
        let leg = Leg::Scatter {
            send_gid,
            destinations: destinations.to_vec(),
        };
        self.submit_legs(at, kind, vec![(leg, tag.to_string(), Vec::new())])
    }

    /// Pull a handed-off request's KV from `source` into `recv_gid`: one
    /// transfer of `receiver_bytes` from a single sender group, or the slices a
    /// pipeline's stages each hold. It lands when every byte is resident at
    /// `recv_gid`.
    ///
    /// Slices that stay inside `recv_gid`'s NVLink domain, or any pull under
    /// [`PdTransfer::Owner`] / a NIC cap / a receiver with no rail peers, are one
    /// gather into `recv_gid`. Otherwise the pull is **rail-balanced** across
    /// the receiver's peers `P[0..D)` (the receiving worker's other groups of
    /// the same size in its domain, by GPU id; the owner is `P[o]`): stage
    /// `i`'s slice crosses the inter fabric into `P[(o + i) mod D]` over that
    /// rank's own NIC (a same-domain stage goes to the owner), one gather per
    /// peer with its stages; then each non-owner peer forwards what it received
    /// to the owner over NVLink, starting when its gather has landed. Inter
    /// legs log tag `rail`, NVLink hops `rail-nvlink`.
    pub fn submit_kv_pull(
        &mut self,
        at: Time,
        source: &KvSource,
        recv_gid: u16,
        receiver_bytes: impl FnOnce() -> u64,
        kind: &'static str,
        tag: &str,
    ) -> TransferId {
        let slices = match source {
            KvSource::Group(send_gid) => {
                return self.submit_transfer(at, *send_gid, recv_gid, receiver_bytes(), kind, tag)
            }
            KvSource::Slices(slices) => slices,
        };
        let Some((peers, owner, buckets)) = self.rail_buckets(recv_gid, slices) else {
            return self.submit_gather(at, slices, recv_gid, kind, tag);
        };
        let mut legs = Vec::with_capacity(buckets.len());
        for (p, bucket) in buckets.into_iter().enumerate() {
            let bytes = self.live_bytes(&bucket);
            if bytes == 0 {
                continue;
            }
            let forward = Leg::Transfer {
                send_gid: peers[p],
                recv_gid,
                bytes,
            };
            let leg = Leg::Gather {
                sources: bucket,
                recv_gid: peers[p],
            };
            let then = match p == owner {
                true => Vec::new(),
                false => vec![(forward, rail_tag(tag, RAIL_NVLINK_TAG))],
            };
            legs.push((leg, rail_tag(tag, RAIL_TAG), then));
        }
        self.submit_legs(at, kind, legs)
    }

    /// Write a decode rank's context back to a pipeline's stages: each
    /// `(stage group, bytes)` slice of `destinations` from `source_gid`. The
    /// reverse of [`Self::submit_kv_pull`]'s slices: one scatter when no slice
    /// leaves the rank's NVLink domain (or under [`PdTransfer::Owner`], a NIC
    /// cap, or no rail peers); otherwise rail-balanced: the owner scatters each
    /// non-owner peer's pieces to it over NVLink, and each peer, once that
    /// scatter has landed (the owner at once), scatters them to its stages over
    /// its own NIC. Stage `i` maps to peer `P[(o + i) mod D]` as in the pull.
    /// It lands when every stage holds its slice.
    pub fn submit_kv_writeback(
        &mut self,
        at: Time,
        source_gid: u16,
        destinations: &[(u16, u64)],
        kind: &'static str,
        tag: &str,
    ) -> TransferId {
        let Some((peers, owner, buckets)) = self.rail_buckets(source_gid, destinations) else {
            return self.submit_scatter(at, source_gid, destinations, kind, tag);
        };
        let mut staged: Vec<(u16, u64)> = Vec::new();
        let mut from_peers = Vec::new();
        let mut legs = Vec::new();
        for (p, bucket) in buckets.into_iter().enumerate() {
            let bytes = self.live_bytes(&bucket);
            if bytes == 0 {
                continue;
            }
            let leg = Leg::Scatter {
                send_gid: peers[p],
                destinations: bucket,
            };
            let leg_tag = rail_tag(tag, RAIL_TAG);
            if p == owner {
                legs.push((leg, leg_tag, Vec::new()));
            } else {
                staged.push((peers[p], bytes));
                from_peers.push((leg, leg_tag));
            }
        }
        if !staged.is_empty() {
            let to_peers = Leg::Scatter {
                send_gid: source_gid,
                destinations: staged,
            };
            legs.push((to_peers, rail_tag(tag, RAIL_NVLINK_TAG), from_peers));
        }
        self.submit_legs(at, kind, legs)
    }

    /// When `id` landed, once: `None` while bytes are still moving at `now`,
    /// and `id` is spent after `Some`. `now` must not go back between calls.
    pub fn landed(&mut self, id: TransferId, now: Time) -> Option<Time> {
        self.advance(now);
        let state = self.transfers[id.0 as usize]
            .as_ref()
            .expect("a transfer is polled until it lands");
        if !state.open.is_empty() || state.landed > now {
            return None;
        }
        let landed = state.landed;
        self.transfers[id.0 as usize] = None;
        self.free_transfers.push(id.0);
        Some(landed)
    }

    /// `id` cannot land before this. Exact while it runs at full speed with no
    /// leg to follow; otherwise the caller asks again when it gets there.
    pub fn earliest_landing(&self, id: TransferId) -> Time {
        let state = self.transfers[id.0 as usize]
            .as_ref()
            .expect("a transfer is polled until it lands");
        let flows = state.open.iter();
        flows
            .map(|&flow| self.engine.earliest_landing(flow))
            .fold(state.landed, Time::max)
    }

    /// Take in every landing up to `now`, starting the legs that follow it.
    fn advance(&mut self, now: Time) {
        while let Some(flow) = self.engine.step(now) {
            let record = self.flows[flow.id.index()].take().expect("a live flow");
            let state = self.transfers[record.transfer.0 as usize]
                .as_mut()
                .expect("a transfer outlives its flows");
            state.open.retain(|&open| open != flow.id);
            state.landed = state.landed.max(flow.landed);
            self.log(&record, flow.work_end, flow.landed);
            for (leg, tag) in record.then {
                let id = record.transfer;
                self.start_leg(id, flow.landed, leg, record.kind, tag, Vec::new());
            }
        }
    }

    /// A transfer of `(leg, tag, legs that start when it lands)`, all from `at`.
    fn submit_legs(
        &mut self,
        at: Time,
        kind: &'static str,
        legs: Vec<(Leg, String, Vec<(Leg, String)>)>,
    ) -> TransferId {
        let state = TransferState {
            open: Vec::with_capacity(legs.len()),
            landed: at,
        };
        let id = match self.free_transfers.pop() {
            Some(slot) => {
                self.transfers[slot as usize] = Some(state);
                TransferId(slot)
            }
            None => {
                self.transfers.push(Some(state));
                TransferId(self.transfers.len() as u32 - 1)
            }
        };
        for (leg, tag, then) in legs {
            self.start_leg(id, at, leg, kind, tag, then);
        }
        id
    }

    fn start_leg(
        &mut self,
        id: TransferId,
        at: Time,
        leg: Leg,
        kind: &'static str,
        tag: String,
        then: Vec<(Leg, String)>,
    ) {
        let Some(priced) = self.price(&leg) else {
            debug_assert!(then.is_empty(), "a leg without bytes has none to pass on");
            return;
        };
        let spec = FlowSpec {
            at,
            latency: priced.latency,
            work: priced.work,
            ports: priced.ports,
        };
        let record = FlowRecord {
            transfer: id,
            submitted: at,
            solo: spec.solo(),
            kind,
            tag,
            rows: priced.rows,
            then,
        };
        let flow = self.engine.submit(spec);
        if flow.index() >= self.flows.len() {
            self.flows.resize_with(flow.index() + 1, || None);
        }
        self.flows[flow.index()] = Some(record);
        let state = self.transfers[id.0 as usize].as_mut();
        state.expect("an open transfer").open.push(flow);
    }

    /// The leg's uncontended time, split at the curve's latency, and the link
    /// time it needs on each port. `None` when nothing moves.
    fn price(&self, leg: &Leg) -> Option<PricedLeg> {
        let (center, slices, center_side) = match leg {
            Leg::Transfer {
                send_gid,
                recv_gid,
                bytes,
            } => return self.price_transfer(*send_gid, *recv_gid, *bytes),
            Leg::Gather { sources, recv_gid } => (*recv_gid, sources, Direction::Recv),
            Leg::Scatter {
                send_gid,
                destinations,
            } => (*send_gid, destinations, Direction::Send),
        };
        let one = self.groups[center as usize];
        if one.count == 0 {
            return None;
        }
        // The one side carries the aggregate over the inter hop when any slice
        // is off-domain, otherwise over the intra hop.
        let mut one_hop = Hop::Intra;
        let mut one_links = one.count;
        let mut total_bytes = 0;
        let mut latency = Time::ZERO;
        let mut slowest = Time::ZERO;
        let mut many: Vec<(u32, Time)> = Vec::with_capacity(slices.len() + 1);
        let mut rows = Vec::new();
        for &(gid, bytes) in slices {
            let other = self.groups[gid as usize];
            if bytes == 0 || other.count == 0 {
                continue;
            }
            total_bytes += bytes;
            let (hop, links, side, center_links) = match center_side {
                Direction::Recv => {
                    let (hop, send_links, recv_links) = self.route(&other, &one);
                    (hop, send_links, Direction::Send, recv_links)
                }
                Direction::Send => {
                    let (hop, send_links, recv_links) = self.route(&one, &other);
                    (hop, recv_links, Direction::Recv, send_links)
                }
            };
            if hop == Hop::Inter && one_hop == Hop::Intra {
                one_hop = Hop::Inter;
                one_links = center_links;
            }
            latency = latency.max(self.hop_latency(hop));
            let link_work = self.link_work(hop, bytes, links);
            slowest = slowest.max(link_work);
            many.push((port(gid, hop, side), link_work));
            if self.logger.is_some() {
                let (send, recv) = match center_side {
                    Direction::Recv => (gid, center),
                    Direction::Send => (center, gid),
                };
                rows.push((send, recv, bytes, self.cost.source(hop).fabric_label()));
            }
        }
        if many.is_empty() {
            return None;
        }
        let aggregate = self.link_work(one_hop, total_bytes, one_links);
        let work = slowest.max(aggregate);
        let mut ports = Vec::with_capacity(many.len() + 1);
        for (port, load) in many {
            add_load(&mut ports, port, load, work);
        }
        ports.push((port(center, one_hop, center_side), aggregate));
        Some(PricedLeg {
            latency,
            work,
            ports,
            rows,
        })
    }

    fn price_transfer(&self, send_gid: u16, recv_gid: u16, bytes: u64) -> Option<PricedLeg> {
        let s = self.groups[send_gid as usize];
        let r = self.groups[recv_gid as usize];
        if s.count == 0 || r.count == 0 {
            return None;
        }
        let (hop, send_links, recv_links) = self.route(&s, &r);
        let cost = self.cost.source(hop);
        let send = cost.link_time(per_link(bytes, send_links));
        let recv = cost.link_time(per_link(bytes, recv_links));
        let solo = send.max(recv);
        // A measured point may lie below the extrapolated latency.
        let latency = self.hop_latency(hop).min(solo);
        let work = |link_time: Time| link_time.max(latency) - latency;
        let rows = match self.logger {
            Some(_) => vec![(send_gid, recv_gid, bytes, cost.fabric_label())],
            None => Vec::new(),
        };
        Some(PricedLeg {
            latency,
            work: solo - latency,
            ports: vec![
                (port(send_gid, hop, Direction::Send), work(send)),
                (port(recv_gid, hop, Direction::Recv), work(recv)),
            ],
            rows,
        })
    }

    /// Link time of `bytes` spread over `links`, without the latency.
    fn link_work(&self, hop: Hop, bytes: u64, links: u16) -> Time {
        let link_time = self.cost.source(hop).link_time(per_link(bytes, links));
        Time::from_ms((link_time.as_ms() - self.hop_latency(hop).as_ms()).max(0.0))
    }

    /// One `gpu_cluster` row per endpoint pair of a landed flow. A logging
    /// failure warns but never aborts the run.
    fn log(&mut self, record: &FlowRecord, work_end: Time, landed: Time) {
        let Some(logger) = self.logger.as_mut() else {
            return;
        };
        for &(send_gid, recv_gid, bytes, fabric) in &record.rows {
            let s = self.groups[send_gid as usize];
            let r = self.groups[recv_gid as usize];
            let entry = GpuClusterEntry {
                net_start_ms: record.submitted.as_ms(),
                net_end_ms: landed.as_ms(),
                src_pool_tag: s.owner_pool_tag,
                src_worker_id: s.owner_worker_id,
                dst_pool_tag: r.owner_pool_tag,
                dst_worker_id: r.owner_worker_id,
                send_gid,
                recv_gid,
                send_count: s.count,
                recv_count: r.count,
                bytes,
                kind: record.kind,
                tag: record.tag.clone(),
                send_end_ms: work_end.as_ms(),
                fabric,
                solo_ms: record.solo.as_ms(),
            };
            if let Err(e) = logger.record(entry) {
                tracing::warn!("gpu_cluster log record failed: {e:#}");
            }
        }
    }

    /// Bytes of `slices` that move: non-empty slices on non-empty groups.
    fn live_bytes(&self, slices: &[(u16, u64)]) -> u64 {
        slices
            .iter()
            .filter(|&&(g, bytes)| bytes > 0 && self.groups[g as usize].count > 0)
            .map(|&(_, bytes)| bytes)
            .sum()
    }

    /// The rail-balanced routing of a PD hand-off between decode rank
    /// `owner_gid` and the stage slices `stages`, or `None` when the transfer
    /// goes through the owner alone: [`PdTransfer::Owner`], a cluster that is
    /// not [`TransferCost::ByDomain`] with one NIC per GPU, an owner with no
    /// single domain or no other rail peer, or no live slice crossing a
    /// domain. `Some((peers, o, buckets))`: the owner is `peers[o]`, and
    /// `buckets[p]` holds the slices that cross on `peers[p]`'s NIC, in stage
    /// order (a same-domain slice stays with the owner).
    fn rail_buckets(
        &mut self,
        owner_gid: u16,
        stages: &[(u16, u64)],
    ) -> Option<(Rc<[u16]>, usize, Vec<Vec<(u16, u64)>>)> {
        if self.pd_transfer != PdTransfer::RailBalanced {
            return None;
        }
        if !matches!(
            self.cost,
            TransferCost::ByDomain {
                nics_per_domain: None,
                ..
            }
        ) {
            return None;
        }
        let domain = self.groups[owner_gid as usize].nvl_domain?;
        let off_domain = |g: &CommGroup| g.nvl_domain != Some(domain);
        let crosses = stages.iter().any(|&(sg, bytes)| {
            let g = &self.groups[sg as usize];
            bytes > 0 && g.count > 0 && off_domain(g)
        });
        if !crosses {
            return None;
        }
        let peers = self.rail_peers(owner_gid);
        if peers.len() < 2 {
            return None;
        }
        let owner = peers.iter().position(|&g| g == owner_gid).unwrap();
        let mut buckets = vec![Vec::new(); peers.len()];
        for (i, &(sg, bytes)) in stages.iter().enumerate() {
            let p = match off_domain(&self.groups[sg as usize]) {
                true => (owner + i) % peers.len(),
                false => owner,
            };
            buckets[p].push((sg, bytes));
        }
        Some((peers, owner, buckets))
    }

    /// The rail peers of group `gid`: `gid` and every other group of the same
    /// GPU count, owned by the same worker (by its first GPU's pool and
    /// worker id) and inside the same NVLink domain, disjoint from each other,
    /// in GPU id order. Each peer's GPUs carry their own NICs. Just `[gid]`
    /// when `gid` has no single domain or was never allocated.
    fn rail_peers(&mut self, gid: u16) -> Rc<[u16]> {
        if self.rail_peers.len() < self.groups.len() {
            self.rail_peers.resize(self.groups.len(), None);
        }
        if let Some(peers) = &self.rail_peers[gid as usize] {
            return Rc::clone(peers);
        }
        let g = self.groups[gid as usize];
        let owner_of = |base: u16| {
            self.gpus
                .get(base as usize)
                .map(|gpu| (gpu.pool, gpu.worker_id))
        };
        let mut peers = vec![gid];
        if let (Some(owner), Some(domain)) = (owner_of(g.base), g.nvl_domain) {
            for (other, h) in self.groups.iter().enumerate() {
                if other == gid as usize
                    || h.count != g.count
                    || h.nvl_domain != Some(domain)
                    || owner_of(h.base) != Some(owner)
                {
                    continue;
                }
                let overlaps = peers.iter().any(|&p| {
                    let p = &self.groups[p as usize];
                    h.base < p.base + p.count && p.base < h.base + h.count
                });
                if !overlaps {
                    peers.push(other as u16);
                }
            }
        }
        peers.sort_by_key(|&p| self.groups[p as usize].base);
        let peers: Rc<[u16]> = peers.into();
        self.rail_peers[gid as usize] = Some(Rc::clone(&peers));
        peers
    }
}

/// Each link's share of `bytes`.
fn per_link(bytes: u64, links: u16) -> u64 {
    (bytes as f64 / links as f64).round() as u64
}

/// Where a handed-off request's KV sits on the prefill side, as a PD hand-off
/// carries it ([`GpuCluster::submit_kv_pull`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KvSource {
    /// One sender comm group holding the whole context; the receiver sizes the
    /// pull with its own KV accounting (`KvAccounting::transfer_bytes`).
    Group(u16),
    /// One `(send group, bytes)` slice per sender, sized by the sender: a
    /// pipeline whose stages each hold only their own layers' KV. Each slice
    /// routes on its own (sender, receiver) hop.
    Slices(Rc<[(u16, u64)]>),
}

/// `gpu_cluster` log tags of a rail-balanced PD transfer's legs: the inter
/// fabric crossing, and the NVLink hop between a rail peer and the owner.
const RAIL_TAG: &str = "rail";
const RAIL_NVLINK_TAG: &str = "rail-nvlink";

/// `leg` appended to the caller's `tag` (`tag/leg`), or `leg` alone.
fn rail_tag(tag: &str, leg: &str) -> String {
    match tag.is_empty() {
        true => leg.to_string(),
        false => format!("{tag}/{leg}"),
    }
}

/// Shared run-level handle: one cluster threaded into the PD pools (see module docs).
pub type SharedGpuCluster = Rc<RefCell<GpuCluster>>;

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a fresh cluster at 1 GB/s analytic per-link cost. The reporting
    /// `gpus` list is irrelevant to timing tests, so we skip `allocate`.
    fn cluster() -> GpuCluster {
        GpuCluster::new(CostSource::analytic(1.0))
    }

    /// Register a group with a throwaway owner identity — these tests probe
    /// timing/contention only, and the cluster has no logger, so the owner is
    /// never read.
    fn reg(c: &mut GpuCluster, base: u16, count: u16) -> u16 {
        c.register_comm_group(base, count, "test", 0)
    }

    /// Start a transfer with a throwaway `kind`/`tag` (no logger attached).
    fn start(c: &mut GpuCluster, s: u16, d: u16, bytes: u64) -> TransferId {
        c.submit_transfer(Time::ZERO, s, d, bytes, "test", "")
    }

    /// When `id` lands with nothing further submitted.
    fn land(c: &mut GpuCluster, id: TransferId) -> Time {
        c.landed(id, Time::from_ms(1e6)).expect("landed by now")
    }

    /// A transfer from 0, run to its landing: groups used one after another
    /// here never share.
    fn xfer(c: &mut GpuCluster, s: u16, d: u16, bytes: u64) -> Time {
        let id = start(c, s, d, bytes);
        land(c, id)
    }

    /// A curve like the measured ones: a 30 µs floor, then a bandwidth that
    /// grows with the message.
    fn curve_ms(bytes: u64) -> f64 {
        let bytes = bytes as f64;
        0.030_617 + bytes / 48.7e6 + 1e-6 * bytes.sqrt()
    }

    #[test]
    fn recv_leg_dominates_when_fewer_dst_links() {
        // 8 send links vs 2 recv links: recv carries bytes/2 per link → slower.
        let mut c = cluster();
        let s = reg(&mut c, 0, 8);
        let d = reg(&mut c, 8, 2);
        let bytes = 8_000_000u64; // 8 MB
        let end = xfer(&mut c, s, d, bytes);
        // send: (8e6/8)/1e6 = 1ms; recv: (8e6/2)/1e6 = 4ms → resident at 4ms.
        assert!((end.as_ms() - 4.0).abs() < 1e-6, "got {}", end.as_ms());
    }

    #[test]
    fn more_links_is_faster_aggregated_bandwidth() {
        let bytes = 8_000_000u64;
        let mut c4 = cluster();
        let s4 = reg(&mut c4, 0, 4);
        let d4 = reg(&mut c4, 4, 4);
        let e4 = xfer(&mut c4, s4, d4, bytes);
        let mut c8 = cluster();
        let s8 = reg(&mut c8, 0, 8);
        let d8 = reg(&mut c8, 8, 8);
        let e8 = xfer(&mut c8, s8, d8, bytes);
        assert!(
            e8.as_ms() < e4.as_ms(),
            "8 links should beat 4: {} vs {}",
            e8.as_ms(),
            e4.as_ms()
        );
    }

    #[test]
    fn a_transfer_alone_takes_the_curves_time_to_the_nanosecond() {
        for bytes in [0, 1, 1024, 4096, 1 << 20, 803_456_000, 2_474_925_824] {
            for (send, recv) in [(1u16, 1u16), (8, 1), (2, 4)] {
                let mut c = GpuCluster::new(CostSource::Curve(curve_ms));
                let s = reg(&mut c, 0, send);
                let d = reg(&mut c, 8, recv);
                let slower = per_link(bytes, send).max(per_link(bytes, recv));
                let expected = Time::from_ms(curve_ms(slower));
                assert_eq!(xfer(&mut c, s, d, bytes), expected);
                // Again on links idle since: the same, from its own start.
                let at = Time::from_ms(2e6);
                let id = c.submit_transfer(at, s, d, bytes, "test", "");
                assert_eq!(c.earliest_landing(id), at + expected);
                assert_eq!(c.landed(id, at + expected), Some(at + expected));
            }
        }
    }

    #[test]
    fn a_gather_alone_takes_the_latency_once_plus_its_slowest_side() {
        let latency =
            2.0 * Time::from_ms(curve_ms(1024)).as_ms() - Time::from_ms(curve_ms(2048)).as_ms();
        let latency = Time::from_ms(latency);
        let work =
            |bytes: u64| Time::from_ms(Time::from_ms(curve_ms(bytes)).as_ms() - latency.as_ms());
        // One receive link drains the aggregate; with four, the 90 MB sender bounds.
        for (links, bytes) in [(1, 100_000_000), (4, 90_000_000)] {
            let mut c = GpuCluster::new(CostSource::Curve(curve_ms));
            let sources: Vec<(u16, u64)> = [3_000_000u64, 90_000_000, 7_000_000]
                .iter()
                .enumerate()
                .map(|(i, &bytes)| (reg(&mut c, i as u16, 1), bytes))
                .collect();
            let d = reg(&mut c, 10, links);
            assert_eq!(
                gather(&mut c, &sources, d),
                latency + work(bytes),
                "{links} receive links"
            );
        }
    }

    #[test]
    fn transfers_on_one_link_share_it() {
        // Two 1 MB transfers between the same groups at once: 1 ms of link
        // time each, so both land at 2 ms.
        let mut c = cluster();
        let s = reg(&mut c, 0, 1);
        let d = reg(&mut c, 1, 1);
        let ids = [
            start(&mut c, s, d, 1_000_000),
            start(&mut c, s, d, 1_000_000),
        ];
        assert_eq!(ids.map(|id| land(&mut c, id)), [Time::from_ms(2.0); 2]);
    }

    #[test]
    fn disjoint_groups_do_not_share() {
        let mut c = cluster();
        let s1 = reg(&mut c, 0, 1);
        let d1 = reg(&mut c, 1, 1);
        let s2 = reg(&mut c, 2, 1);
        let d2 = reg(&mut c, 3, 1);
        let bytes = 1_000_000u64;
        let ids = [start(&mut c, s1, d1, bytes), start(&mut c, s2, d2, bytes)];
        let [e1, e2] = ids.map(|id| land(&mut c, id));
        assert!((e1.as_ms() - 1.0).abs() < 1e-6);
        assert!(
            (e2.as_ms() - 1.0).abs() < 1e-6,
            "disjoint groups should not queue: {}",
            e2.as_ms()
        );
    }

    #[test]
    fn a_slow_receiver_leaves_the_rest_of_the_senders_links() {
        // 8 MB from 8 links into 2: 4 ms alone, using a quarter of the sender.
        // 8 MB to a fast receiver needs the whole sender for 1 ms. Together
        // both run at 1 / 1.25 = 0.8 until the second lands at 1.25 ms; the
        // first has 3 of its 4 ms left then.
        let mut c = cluster();
        let s = reg(&mut c, 0, 8);
        let slow = reg(&mut c, 8, 2);
        let fast = reg(&mut c, 10, 8);
        let ids = [
            start(&mut c, s, slow, 8_000_000),
            start(&mut c, s, fast, 8_000_000),
        ];
        let landed = ids.map(|id| land(&mut c, id));
        assert_eq!(landed, [Time::from_ms(4.25), Time::from_ms(1.25)]);
    }

    /// Multi-source gather with a throwaway kind/tag (no logger).
    fn gather(c: &mut GpuCluster, sources: &[(u16, u64)], d: u16) -> Time {
        let id = c.submit_gather(Time::ZERO, sources, d, "test", "");
        land(c, id)
    }

    #[test]
    fn gather_runs_senders_in_parallel_not_serialized() {
        // A=2MB, B=6MB, each over a 1-link sender, into a 2-link receiver.
        // Senders run in parallel → send bound = slowest = 6ms; receiver drains
        // the 8MB aggregate over 2 links = 4ms → arrival = max(6,4) = 6ms.
        // Analytic α=0. (N serialized per-source transfers would cost 8ms.)
        let mut c = cluster();
        let sa = reg(&mut c, 0, 1);
        let sb = reg(&mut c, 1, 1);
        let d = reg(&mut c, 2, 2);
        let end = gather(&mut c, &[(sa, 2_000_000), (sb, 6_000_000)], d);
        assert!((end.as_ms() - 6.0).abs() < 1e-6, "got {}", end.as_ms());
    }

    #[test]
    fn gather_receiver_drains_the_aggregate() {
        // 4 sources × 1MB into a 2-link receiver. Each 1-link sender pushes
        // 1MB=1ms in parallel; the receiver drains 4MB/2=2MB per link=2ms →
        // arrival = max(1,2) = 2ms. Four serialized transfers would cost 4ms.
        let mut c = cluster();
        let d = reg(&mut c, 0, 2);
        let srcs: Vec<(u16, u64)> = (0..4)
            .map(|i| (reg(&mut c, 10 + i, 1), 1_000_000))
            .collect();
        let end = gather(&mut c, &srcs, d);
        assert!((end.as_ms() - 2.0).abs() < 1e-6, "got {}", end.as_ms());
    }

    #[test]
    fn a_gather_loads_each_sender_by_its_own_slice() {
        // 2 MB and 6 MB from 1-link senders: 6 ms alone, a third of A's link.
        // A's own 1 MB transfer needs its whole link for 1 ms: both run at
        // 1 / (1 + 1/3) = 0.75 to 4/3 ms, the gather then has 5 ms left.
        let mut c = cluster();
        let sa = reg(&mut c, 0, 1);
        let sb = reg(&mut c, 1, 1);
        let d = reg(&mut c, 2, 2);
        let other = reg(&mut c, 4, 1);
        let sources = [(sa, 2_000_000), (sb, 6_000_000)];
        let gathered = c.submit_gather(Time::ZERO, &sources, d, "test", "");
        let sent = start(&mut c, sa, other, 1_000_000);
        let landed = [gathered, sent].map(|id| land(&mut c, id).as_ns());
        assert!(landed[0].abs_diff(6_333_333) <= 1, "{landed:?}");
        assert!(landed[1].abs_diff(1_333_333) <= 1, "{landed:?}");
    }

    #[test]
    fn gather_single_source_matches_transfer_arrival() {
        // One source, 4-link sender → 2-link receiver, 8MB. send 8MB/4=2ms, recv
        // 8MB/2=4ms → arrival 4ms — identical to the equivalent submit_transfer
        // (α + max(a−α, b−α) ≡ max(a, b); α=0 here anyway).
        let mut c = cluster();
        let s = reg(&mut c, 0, 4);
        let d = reg(&mut c, 4, 2);
        let g = gather(&mut c, &[(s, 8_000_000)], d);
        assert!((g.as_ms() - 4.0).abs() < 1e-6, "got {}", g.as_ms());
    }

    #[test]
    fn scatter_lands_after_its_slowest_side() {
        // A 2-link sender scatters 2 MB and 6 MB to two 1-link receivers: they
        // ingest in parallel (2 ms, 6 ms) while the sender drains 8 MB over 2
        // links (4 ms).
        let mut c = cluster();
        let s = reg(&mut c, 0, 2);
        let ra = reg(&mut c, 2, 1);
        let rb = reg(&mut c, 3, 1);
        let slices = [(ra, 2_000_000), (rb, 6_000_000)];
        let id = c.submit_scatter(Time::ZERO, s, &slices, "test", "");
        assert_eq!(land(&mut c, id), Time::from_ms(6.0));
    }

    // ── NVLink domains and per-pair cost selection ──────────────────────────

    /// Fabric-aware cluster: intra at 10 GB/s, inter at 1 GB/s (analytic).
    fn fabric_cluster(net: ClusterNetwork) -> GpuCluster {
        GpuCluster::new(net)
    }

    fn by_domain() -> ClusterNetwork {
        ClusterNetwork::by_domain(CostSource::analytic(10.0), CostSource::analytic(1.0))
    }

    fn domains(c: &GpuCluster) -> Vec<u16> {
        c.gpus.iter().map(|g| g.nvl_domain).collect()
    }

    #[test]
    fn packed_placement_is_id_over_catalog_domain_size() {
        // B200 has nvl_domain_size 8: blocks of 4, 4, 8, 4 fill domains 0, 0, 1, 2.
        let mut c = cluster();
        c.allocate(0, 0, 4, "NVIDIA B200", "prefill");
        c.allocate(0, 1, 4, "NVIDIA B200", "prefill");
        c.allocate(1, 0, 8, "NVIDIA B200", "decode");
        c.allocate(1, 1, 4, "NVIDIA B200", "decode");
        let expected: Vec<u16> = (0..20u16).map(|id| id / 8).collect();
        assert_eq!(domains(&c), expected);
    }

    #[test]
    fn packed_placement_opens_a_domain_per_gpu_type_and_unknown_is_one() {
        // 2 B200 then 2 H200 (a different type opens a new domain), then 2 GPUs
        // the catalog does not list (one GPU per domain).
        let mut c = cluster();
        c.allocate(0, 0, 2, "NVIDIA B200", "prefill");
        c.allocate(1, 0, 2, "NVIDIA H200", "decode");
        c.allocate(2, 0, 2, "No Such GPU", "x");
        assert_eq!(domains(&c), vec![0, 0, 1, 1, 2, 3]);
    }

    #[test]
    fn explicit_placement_overrides_packing() {
        let mut c =
            fabric_cluster(by_domain().with_placement(NvlPlacement::Explicit(vec![3, 3, 5, 5])));
        c.allocate(0, 0, 4, "NVIDIA B200", "prefill");
        assert_eq!(domains(&c), vec![3, 3, 5, 5]);
    }

    #[test]
    fn same_domain_pair_takes_intra_cross_domain_takes_inter() {
        // 16 B200 → domains 0 (ids 0..8) and 1 (ids 8..16).
        let mut c = fabric_cluster(by_domain());
        c.allocate(0, 0, 16, "NVIDIA B200", "x");
        let a = reg(&mut c, 0, 4); // domain 0
        let b = reg(&mut c, 4, 4); // domain 0
        let d = reg(&mut c, 8, 4); // domain 1
        let bytes = 4_000_000u64; // 1 MB per link on 4 links
                                  // Same domain: 1 MB / 10 GB/s = 0.1 ms.
        let intra = xfer(&mut c, a, b, bytes);
        assert!(
            (intra.as_ms() - 0.1).abs() < 1e-9,
            "intra {}",
            intra.as_ms()
        );
        // Cross domain on a's NICs, which the NVLink send did not occupy:
        // 1 MB / 1 GB/s = 1 ms from t=0.
        let inter = xfer(&mut c, a, d, bytes);
        assert!(
            (inter.as_ms() - 1.0).abs() < 1e-9,
            "inter {}",
            inter.as_ms()
        );
    }

    #[test]
    fn group_spanning_domains_and_unallocated_groups_are_inter() {
        let mut c = fabric_cluster(by_domain());
        c.allocate(0, 0, 16, "NVIDIA B200", "x");
        let span = reg(&mut c, 4, 8); // ids 4..12 span domains 0 and 1
        let inside = reg(&mut c, 4, 4); // domain 0
        let ghost_a = reg(&mut c, 100, 1); // never allocated
        let ghost_b = reg(&mut c, 101, 1);
        // 8 MB over the 4-link side = 2 MB per link at 1 GB/s = 2 ms.
        let e = xfer(&mut c, span, inside, 8_000_000);
        assert!((e.as_ms() - 2.0).abs() < 1e-9, "span {}", e.as_ms());
        let g = xfer(&mut c, ghost_a, ghost_b, 1_000_000);
        assert!((g.as_ms() - 1.0).abs() < 1e-9, "unallocated {}", g.as_ms());
    }

    #[test]
    fn uniform_cost_ignores_domains() {
        // The single-source cluster prices a same-domain pair like any other.
        let mut c = cluster(); // 1 GB/s
        c.allocate(0, 0, 8, "NVIDIA B200", "x");
        let a = reg(&mut c, 0, 4);
        let b = reg(&mut c, 4, 4);
        let e = xfer(&mut c, a, b, 4_000_000);
        assert!((e.as_ms() - 1.0).abs() < 1e-9, "got {}", e.as_ms());
    }

    #[test]
    fn nics_per_domain_cap_inter_links_only() {
        // 2 NICs per domain: an 8-GPU group in one domain moves inter-domain
        // bytes over 2 links; intra-domain traffic still uses all 8.
        let mut c = fabric_cluster(by_domain().with_nics_per_domain(2));
        c.allocate(0, 0, 24, "NVIDIA B200", "x");
        let a = reg(&mut c, 0, 8); // domain 0
        let b = reg(&mut c, 8, 8); // domain 1
        let wide = reg(&mut c, 4, 16); // spans domains 0..=2 → 3 domains, 6 NICs
        let c2 = reg(&mut c, 16, 8); // domain 2
                                     // Inter: 8 MB / 2 links = 4 MB at 1 GB/s = 4 ms.
        let e = xfer(&mut c, a, b, 8_000_000);
        assert!((e.as_ms() - 4.0).abs() < 1e-9, "inter {}", e.as_ms());
        // Spanning sender has min(16, 2×3) = 6 links, receiver 2: 12 MB / 2 = 6 ms
        // (both groups are fresh, so it starts at 0).
        let w = xfer(&mut c, wide, c2, 12_000_000);
        assert!((w.as_ms() - 6.0).abs() < 1e-9, "wide {}", w.as_ms());
    }

    #[test]
    fn gather_mixed_sources_drains_receiver_over_inter() {
        // Receiver in domain 0; one source in domain 0 (intra, 10 GB/s), one in
        // domain 1 (inter, 1 GB/s). 1-link groups, 1 MB each.
        let mut c = fabric_cluster(by_domain());
        c.allocate(0, 0, 16, "NVIDIA B200", "x");
        let d = reg(&mut c, 0, 1);
        let near = reg(&mut c, 1, 1);
        let far = reg(&mut c, 8, 1);
        // near: 0.1 ms; far: 1 ms; receiver drains 2 MB over inter = 2 ms.
        let end = gather(&mut c, &[(near, 1_000_000), (far, 1_000_000)], d);
        assert!((end.as_ms() - 2.0).abs() < 1e-9, "got {}", end.as_ms());
        // All-near gather drains intra: two near sources into a fresh receiver.
        let d2 = reg(&mut c, 2, 1);
        let near2 = reg(&mut c, 3, 1);
        let near3 = reg(&mut c, 4, 1);
        let end2 = gather(&mut c, &[(near2, 1_000_000), (near3, 1_000_000)], d2);
        assert!((end2.as_ms() - 0.2).abs() < 1e-9, "got {}", end2.as_ms());
    }

    #[test]
    fn log_records_the_chosen_fabric_per_transfer() {
        use arrow_array::{Array, StringArray};
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

        let dir = tempfile::tempdir().unwrap();
        let mut c = fabric_cluster(ClusterNetwork::by_domain(
            CostSource::analytic_on(10.0, Fabric::Nvlink),
            CostSource::analytic_on(1.0, Fabric::Roce),
        ));
        c.attach_logger(dir.path());
        c.allocate(0, 0, 16, "NVIDIA B200", "x");
        let a = reg(&mut c, 0, 4);
        let b = reg(&mut c, 4, 4);
        let d = reg(&mut c, 8, 4);
        // Both at once: the shorter NVLink transfer lands, and logs, first.
        let ids = [start(&mut c, a, b, 1_000), start(&mut c, a, d, 1_000)];
        for id in ids {
            land(&mut c, id);
        }
        drop(c); // flushes the logger
        let file = std::fs::File::open(dir.path().join("raw/gpu_cluster.parquet")).unwrap();
        let batch = ParquetRecordBatchReaderBuilder::try_new(file)
            .unwrap()
            .build()
            .unwrap()
            .next()
            .unwrap()
            .unwrap();
        let fabric = batch
            .column_by_name("fabric")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        // Same domain → the intra source's fabric; cross domain → the inter one.
        assert_eq!(fabric.len(), 2);
        assert_eq!(fabric.value(0), "nvlink");
        assert_eq!(fabric.value(1), "roce");
    }
    #[test]
    fn nvlink_and_nics_are_shared_apart() {
        // A long inter-domain send from `a` must not delay `a`'s NVLink send to
        // a same-domain peer started at the same time, and vice versa.
        let mut c = fabric_cluster(by_domain());
        c.allocate(0, 0, 16, "NVIDIA B200", "x");
        let a = reg(&mut c, 0, 1); // domain 0
        let near = reg(&mut c, 1, 1); // domain 0
        let far = reg(&mut c, 8, 1); // domain 1

        // Inter at 1 GB/s: 10 MB and 1 MB share the NIC, 2 ms to the short
        // one's end and 11 ms to the long one's. Intra at 10 GB/s: 1 MB alone
        // on the NVLink port.
        let ids = [
            start(&mut c, a, far, 10_000_000),
            start(&mut c, a, far, 1_000_000),
            start(&mut c, a, near, 1_000_000),
        ];
        let landed = ids.map(|id| land(&mut c, id));
        assert_eq!(landed, [11.0, 2.0, 0.1].map(Time::from_ms));
    }

    // ── Rail-balanced PD transfers ──────────────────────────────────────────

    /// A PP4 prefill (stages = GPUs 0..4, domain 0; GPUs 4..8 pad the node)
    /// and one decode worker of 4 single-GPU ranks (GPUs 8..12, domain 1),
    /// inter at 1 GB/s and intra at `intra_gbps`. Returns the cluster, the
    /// stage groups and the decode rank groups.
    fn pp_pd(intra_gbps: f64, pd_transfer: PdTransfer) -> (GpuCluster, Vec<u16>, Vec<u16>) {
        let net =
            ClusterNetwork::by_domain(CostSource::analytic(intra_gbps), CostSource::analytic(1.0))
                .with_pd_transfer(pd_transfer);
        let mut c = fabric_cluster(net);
        for stage in 0..8 {
            c.allocate(0, stage, 1, "NVIDIA B200", "prefill");
        }
        c.allocate(1, 0, 4, "NVIDIA B200", "decode");
        let stages = (0..4).map(|s| reg(&mut c, s, 1)).collect();
        let ranks = (8..12).map(|g| reg(&mut c, g, 1)).collect();
        (c, stages, ranks)
    }

    fn slices(stages: &[u16], bytes: u64) -> KvSource {
        KvSource::Slices(stages.iter().map(|&s| (s, bytes)).collect())
    }

    fn pull(c: &mut GpuCluster, source: &KvSource, owner: u16) -> Time {
        let id = c.submit_kv_pull(Time::ZERO, source, owner, || 0, "pd_kv_pull", "");
        land(c, id)
    }

    #[test]
    fn rail_pull_spreads_stages_over_the_decode_nics() {
        // 4 × 1 MB slices into rank 2. Owner-only: 4 MB drain the owner's one
        // NIC at 1 GB/s = 4 ms.
        let (mut c, stages, ranks) = pp_pd(10.0, PdTransfer::Owner);
        let owner_only = pull(&mut c, &slices(&stages, 1_000_000), ranks[2]);
        assert!(
            (owner_only.as_ms() - 4.0).abs() < 1e-9,
            "owner {}",
            owner_only.as_ms()
        );
        // Rail-balanced with a near-free NVLink hop: every rank's NIC carries
        // one slice, 1 ms, a quarter of the owner-only pull.
        let (mut c, stages, ranks) = pp_pd(1e9, PdTransfer::RailBalanced);
        let rail = pull(&mut c, &slices(&stages, 1_000_000), ranks[2]);
        assert!((rail.as_ms() - 1.0).abs() < 1e-6, "rail {}", rail.as_ms());
        // At 10 GB/s NVLink the three forwarded pieces start at 1 ms and share
        // the owner's NVLink receive: 1 + 3 × 0.1 ms.
        let (mut c, stages, ranks) = pp_pd(10.0, PdTransfer::RailBalanced);
        let rail = pull(&mut c, &slices(&stages, 1_000_000), ranks[2]);
        assert!(
            (rail.as_ms() - 1.3).abs() < 1e-9,
            "rail+nvlink {}",
            rail.as_ms()
        );
        // Two pulls into different ranks at once: every NIC carries two
        // slices, and the forwards of both start at 2 ms.
        let (mut c, stages, ranks) = pp_pd(10.0, PdTransfer::RailBalanced);
        let source = slices(&stages, 1_000_000);
        let ids = [0, 2].map(|owner| {
            let owner = ranks[owner];
            c.submit_kv_pull(Time::ZERO, &source, owner, || 0, "pd_kv_pull", "")
        });
        assert_eq!(ids.map(|id| land(&mut c, id)), [Time::from_ms(2.3); 2]);
    }

    #[test]
    fn rail_peers_of_a_multi_node_decode_replica_are_the_owners_node_ranks() {
        // A PP4 prefill (GPUs 0..4, domain 0, padded to 8) and one EP64 decode
        // replica over GPUs 8..72: eight B200 domains of eight ranks (1..=8),
        // each rank a one-GPU group, beside the replica's 64-GPU group.
        let mut c = fabric_cluster(by_domain());
        for stage in 0..8 {
            c.allocate(0, stage, 1, "NVIDIA B200", "prefill");
        }
        c.allocate(1, 0, 64, "NVIDIA B200", "decode");
        let stages: Vec<u16> = (0..4).map(|s| reg(&mut c, s, 1)).collect();
        let ranks: Vec<u16> = (8..72).map(|g| reg(&mut c, g, 1)).collect();
        let replica = reg(&mut c, 8, 64);
        assert_eq!(c.groups[replica as usize].nvl_domain, None);
        // Rank 27 sits in domain 4 with ranks 24..32: those are its rail
        // peers, not the replica's ranks on other nodes.
        let owner = ranks[27];
        assert_eq!(c.groups[owner as usize].nvl_domain, Some(4));
        assert_eq!(&*c.rail_peers(owner), &ranks[24..32]);
        // The owner is peer 3: stage i crosses on rank 27 + i's NIC, 1 MB
        // each at 1 GB/s; the three forwards then share the owner's NVLink
        // receive at 10 GB/s.
        let done = pull(&mut c, &slices(&stages, 1_000_000), owner);
        assert!((done.as_ms() - 1.3).abs() < 1e-9, "rail {}", done.as_ms());
        let stage_slices: Vec<(u16, u64)> = stages.iter().map(|&s| (s, 1_000_000)).collect();
        let (_, o, buckets) = c.rail_buckets(owner, &stage_slices).unwrap();
        assert_eq!(o, 3);
        for (p, bucket) in buckets.iter().enumerate() {
            let expected: Vec<(u16, u64)> = match p {
                3..=6 => vec![stage_slices[p - 3]],
                _ => Vec::new(),
            };
            assert_eq!(*bucket, expected, "peer {p}");
        }
        // A pull into the replica's whole group (no single domain) is the
        // owner gather: 4 MB over its 64 NICs.
        let at = Time::from_ms(2e6);
        let whole = c.submit_kv_pull(
            at,
            &slices(&stages, 1_000_000),
            replica,
            || 0,
            "pd_kv_pull",
            "",
        );
        assert!(c.rail_buckets(replica, &[(stages[0], 1)]).is_none());
        assert_eq!(c.earliest_landing(whole), at + Time::from_ms(1.0));
    }

    #[test]
    fn rail_pull_inside_one_domain_is_the_owner_gather() {
        // Decode ranks in the stages' domain: the pull is today's gather into
        // the owner, whatever the routing switch says.
        let build = |pd_transfer| {
            let mut c = fabric_cluster(by_domain().with_pd_transfer(pd_transfer));
            for stage in 0..4 {
                c.allocate(0, stage, 1, "NVIDIA B200", "prefill");
            }
            c.allocate(1, 0, 4, "NVIDIA B200", "decode");
            let stages: Vec<u16> = (0..4).map(|s| reg(&mut c, s, 1)).collect();
            let ranks: Vec<u16> = (4..8).map(|g| reg(&mut c, g, 1)).collect();
            (c, stages, ranks)
        };
        let (mut rail, stages, ranks) = build(PdTransfer::RailBalanced);
        let (mut owner, _, _) = build(PdTransfer::Owner);
        let source = slices(&stages, 1_000_000);
        let a = pull(&mut rail, &source, ranks[1]);
        let b = pull(&mut owner, &source, ranks[1]);
        assert_eq!(a, b);
        // 4 MB over the owner's one NVLink receive at 10 GB/s.
        assert!((a.as_ms() - 0.4).abs() < 1e-9, "intra {}", a.as_ms());
    }

    #[test]
    fn rail_writeback_scatters_over_nvlink_then_each_nic() {
        let destinations = |stages: &[u16]| -> Vec<(u16, u64)> {
            stages.iter().map(|&s| (s, 1_000_000)).collect()
        };
        // Owner-only: the owner's NIC sends all 4 MB = 4 ms.
        let (mut c, stages, ranks) = pp_pd(10.0, PdTransfer::Owner);
        let owner_only = c.submit_kv_writeback(
            Time::ZERO,
            ranks[0],
            &destinations(&stages),
            "pd_kv_writeback",
            "",
        );
        let owner_only = land(&mut c, owner_only);
        assert!(
            (owner_only.as_ms() - 4.0).abs() < 1e-9,
            "owner {}",
            owner_only.as_ms()
        );
        // Rail: the owner scatters 3 MB over NVLink (0.3 ms), then each of the
        // other ranks sends its 1 MB (1 ms); the owner's own slice leaves at 0.
        let (mut c, stages, ranks) = pp_pd(10.0, PdTransfer::RailBalanced);
        let rail = c.submit_kv_writeback(
            Time::ZERO,
            ranks[0],
            &destinations(&stages),
            "pd_kv_writeback",
            "",
        );
        let rail = land(&mut c, rail);
        assert!((rail.as_ms() - 1.3).abs() < 1e-9, "rail {}", rail.as_ms());
    }

    #[test]
    fn rail_pull_logs_inter_legs_and_nvlink_hops() {
        use arrow_array::{Array, StringArray};
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

        let dir = tempfile::tempdir().unwrap();
        let (mut c, stages, ranks) = pp_pd(10.0, PdTransfer::RailBalanced);
        c.attach_logger(dir.path());
        pull(&mut c, &slices(&stages, 1_000_000), ranks[0]);
        drop(c);
        let file = std::fs::File::open(dir.path().join("raw/gpu_cluster.parquet")).unwrap();
        let batch = ParquetRecordBatchReaderBuilder::try_new(file)
            .unwrap()
            .build()
            .unwrap()
            .next()
            .unwrap()
            .unwrap();
        let column = |name: &str| {
            batch
                .column_by_name(name)
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap()
                .clone()
        };
        let (tag, kind) = (column("tag"), column("kind"));
        let mut tags: Vec<&str> = (0..tag.len()).map(|i| tag.value(i)).collect();
        tags.sort_unstable();
        assert_eq!(
            tags,
            [
                "rail",
                "rail",
                "rail",
                "rail",
                "rail-nvlink",
                "rail-nvlink",
                "rail-nvlink"
            ]
        );
        assert!((0..kind.len()).all(|i| kind.value(i) == "pd_kv_pull"));
    }
}
