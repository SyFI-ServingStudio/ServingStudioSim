//! `GpuCluster` — the unified GPU registry **and** inter-worker transfer timing
//! oracle (L5 / `doc/detailed_design/L5.md`).
//!
//! Two roles folded into one object:
//!   1. **Registry** — flat `gpus: Vec<GpuInfo>` indexed by run-level GPU id
//!      (0..N). Workers self-register their owned block at construction via
//!      [`GpuCluster::allocate`]; the resulting list is what L7 serializes into
//!      `raw/run_meta.json` (the reporting subset is the `gpus` field; `groups`
//!      / `cost` are `#[serde(skip)]`).
//!   2. **Timing oracle** — per-**comm-group** send/recv free-times, fed by a
//!      [`CostSource`] (profiled `p2p_inter` kernel or analytic bandwidth).
//!      [`submit_transfer`](GpuCluster::submit_transfer) is called by PD decode
//!      workers each handoff; compute is NOT modeled here (it lives in each
//!      worker's iteration FSM via `start_iter → compute_end`).
//!
//! Why per-group state (not per-GPU): the members of a comm group always sync —
//! every transfer using a group writes the same `send_free` (or `recv_free`) to
//! every GPU in the range. Per-GPU storage duplicated that one value across the
//! range and forced a O(count) loop on every submit; per-group state is O(1).
//! Workers register their group once at construction ([`register_comm_group`])
//! and receive a `u16` id that flows through `PrefillDone` / `Handoff` /
//! `TransferPlan` — no `(base, count)` plumbing anymore.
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
//! chosen source's fabric. A group keeps separate send/recv free-times for the
//! two hops: its NVLink ports and its NICs are different engines, so an
//! inter-node KV pull does not delay the same GPUs' NVLink traffic (a
//! pipeline's stage activations). With one NIC per GPU (the default; B200 and
//! H200 nodes carry one 400G CX-7 per GPU) a group's inter links are its own
//! GPUs' NICs, so per-group NIC state is per-GPU NIC state.
//!
//! Inter-node proxy: a GPU type with no measured `p2p_inter` rows can price
//! its inter-domain link on another GPU's measured curve
//! ([`ClusterNetwork::profiled`]'s `inter_gpu`, config
//! `network.inter_profile_gpu`). It is explicit, never a silent rename: the
//! source is [`CostSource::ProxyKernel`] and its log rows read
//! `<fabric>@<proxy gpu>`.
//!
//! Send/recv coupling: the two legs share a single `start` time =
//! `max(now, all src.send_free, all dst.recv_free)`. A receiver cannot start
//! pulling before the sender has a free send link to push from; a sender cannot
//! start pushing before the receiver has a free recv link to drain into.
//! Modeling them as independent legs (the previous shape) under-counted
//! contention: a `dst.recv_free` could be written ahead of the actual byte
//! arrival when the sender was the bottleneck, letting a subsequent transfer to
//! the same dst start too early. Within the shared `start`, send/recv durations
//! still differ when link counts differ (each side's `bytes/count` × link cost),
//! and each side's free-time advances by its own duration — so the slower side
//! still bounds `pull_end` = `max(send_end, recv_end)`. The whole object is
//! shared (`Rc<RefCell<>>`, like `SharedRequests`) across the PD pools because a
//! transfer touches GPUs owned by two different workers/pools.

use std::cell::{OnceCell, RefCell};
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

use anyhow::Context;
use serde::Serialize;

use crate::common::{Fabric, Time};
use crate::log::{GpuClusterEntry, NetworkLogger};
use crate::timing::kernels::{
    P2pInterKernel, P2pInterKernelConfig, P2pInterKernelInput, P2pIntraKernel,
    P2pIntraKernelConfig, P2pIntraKernelInput,
};
use crate::timing::PerfApiBridge;
use crate::worker::kv::{KvAccounting, KvCacheReport, KvOverhead, SharedTiersReports};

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
        }
    }

    /// One-time per-link **latency** (α): the p2p curve's y-intercept — the cost
    /// of an ~empty transfer, all setup/propagation, no bytes. Extrapolated
    /// linearly to 0 bytes from the two smallest profiled sweep points (both deep
    /// in the latency-bound floor, so the extrapolation is ≈ the floor value):
    /// `α = 2·t(b0) − t(2·b0)`. `Analytic` is a pure bandwidth line with no floor
    /// (α = 0). This is the cost a gather pays **once**, not per source.
    fn latency(&self) -> Time {
        match self {
            CostSource::Analytic { .. } => Time::ZERO,
            CostSource::Kernel(_) | CostSource::ProxyKernel { .. } | CostSource::IntraKernel(_) => {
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

/// Everything the cluster needs to price transfers: the cost per pair and where
/// each GPU sits. `GpuCluster::new(cost_source)` keeps the single-source
/// behavior; a deployment opts into fabric-aware pricing by passing
/// [`ClusterNetwork::by_domain`] (or [`ClusterNetwork::profiled`]).
pub struct ClusterNetwork {
    pub cost: TransferCost,
    pub placement: NvlPlacement,
}

impl From<CostSource> for ClusterNetwork {
    fn from(cost: CostSource) -> Self {
        Self {
            cost: TransferCost::Uniform(cost),
            placement: NvlPlacement::Packed,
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
    pub fn profiled(
        name: &str,
        gpu_name: &str,
        inter_fabric: Fabric,
        inter_gpu: Option<&str>,
        bridge: &PerfApiBridge,
    ) -> anyhow::Result<Self> {
        let intra = Self::profiled_intra(name, gpu_name, bridge)?;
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
        bridge: &PerfApiBridge,
    ) -> anyhow::Result<Self> {
        Ok(Self::within_domain(Self::profiled_intra(
            name, gpu_name, bridge,
        )?))
    }

    fn profiled_intra(
        name: &str,
        gpu_name: &str,
        bridge: &PerfApiBridge,
    ) -> anyhow::Result<CostSource> {
        let intra = P2pIntraKernel::build(
            name.to_string(),
            P2pIntraKernelConfig {
                backends: vec!["nccl"],
                gpu_name: gpu_name.to_string(),
                fabric: Fabric::Nvlink,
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
/// all-to-all group elsewhere). Each group carries both directional free-times
/// — `send_free` for when it's acting as a transfer's src side, `recv_free` for
/// when it's acting as the dst side — so one register-once group covers both
/// directions a worker may operate in. Members of a group always sync; per-GPU
/// stream state would duplicate the same value across the range.
#[derive(Clone, Copy, Debug)]
struct CommGroup {
    /// First GPU id in this group; members are the contiguous block
    /// `[base, base+count)`. Exported (with `count`) via
    /// [`comm_groups`](GpuCluster::comm_groups) into `run_meta.json`.
    base: u16,
    /// Number of GPUs = link count for aggregate-bandwidth math.
    count: u16,
    /// Earliest time this group's send streams are idle, per [`Hop`]: the
    /// NVLink ports (`Intra`) and the NICs (`Inter`) are separate engines, so
    /// an inter-node pull does not hold the group's NVLink sends (stage
    /// activations) and vice versa. A uniform or single-domain cluster routes
    /// every transfer as `Intra`, so only slot 0 is ever used there.
    send_free: [Time; 2],
    /// Earliest time this group's recv streams are idle, per [`Hop`].
    recv_free: [Time; 2],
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
            report: Arc::new(accounting.report(max_model_len)),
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
    /// by the `u16` id returned at registration time; each `submit_transfer`
    /// touches exactly one src group + one dst group, no per-GPU loop.
    #[serde(skip)]
    groups: Vec<CommGroup>,
    /// Per-link transfer cost per (src, dst) pair (see [`TransferCost`]).
    #[serde(skip)]
    cost: TransferCost,
    /// One-time per-link latency α of the intra / inter source (equal for a
    /// uniform cost), evaluated on a hop's first gather and kept: α is a pure
    /// function of the fixed curve. Lazy because a dry-run build constructs the
    /// cluster before any kernel cache exists.
    #[serde(skip)]
    latency: [OnceCell<Time>; 2],
    /// How GPU ids map to NVLink domains, and the packed placement's cursor.
    #[serde(skip)]
    placement: NvlPlacement,
    #[serde(skip)]
    pack: PackCursor,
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
        let ClusterNetwork { cost, placement } = network.into();
        Self {
            gpus: Vec::new(),
            groups: Vec::new(),
            cost,
            latency: [OnceCell::new(), OnceCell::new()],
            placement,
            pack: PackCursor::default(),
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
                    pack.size = crate::common::gpu::nvl_domain_size(name)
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
    /// cluster (PD / AFD) when `cfg.io.log_dir` is set; every subsequent
    /// [`submit_transfer`](GpuCluster::submit_transfer) then records one row. A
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
            send_free: [Time::ZERO; 2],
            recv_free: [Time::ZERO; 2],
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

    /// GPUs (link count) of comm group `gid`.
    pub fn group_gpus(&self, gid: u16) -> u16 {
        self.groups[gid as usize].count
    }

    /// The NVLink domain holding every GPU of comm group `gid`; `None` when
    /// it spans several or was never allocated.
    pub fn group_domain(&self, gid: u16) -> Option<u16> {
        self.groups[gid as usize].nvl_domain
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

    /// Submit `bytes` from `send_gid` (acting as src) to `recv_gid` (acting as
    /// dst), starting no earlier than `now`. Modeled as one **synchronized**
    /// collective: the transfer begins only once both the src group's send
    /// streams and the dst group's recv streams are idle, and both sides remain
    /// busy until the **bottleneck** side finishes. So the duration is
    /// `max(send_dur, recv_dur)` where each leg's hypothetical-at-full-bw time
    /// is `bytes / side_count / per_link_bw`; the faster side is throttled
    /// (buffers fill / drain at the slower side's pace) and its link is busy
    /// for the full collective duration, not just its own. Returns the time
    /// the KV is resident at the destination = `start + transfer_dur`.
    /// `send_gid` and `recv_gid` may refer to the same group (a self-loop is a
    /// no-op in practice but the API accepts it).
    ///
    /// `kind` (a stable category literal, e.g. `pd_kv_pull`) and `tag` (a
    /// free-form per-deployment identifier, often `""`) are recorded verbatim into
    /// the `gpu_cluster` log alongside the resolved `start`/`end` window and both
    /// endpoints' worker identity — but only when a [`NetworkLogger`] is attached;
    /// otherwise they are ignored and `tag` is never cloned.
    pub fn submit_transfer(
        &mut self,
        now: Time,
        send_gid: u16,
        recv_gid: u16,
        bytes: u64,
        kind: &'static str,
        tag: &str,
    ) -> Time {
        let s = self.groups[send_gid as usize];
        let r = self.groups[recv_gid as usize];
        if s.count == 0 || r.count == 0 {
            return now;
        }
        let (hop, send_links, recv_links) = self.route(&s, &r);
        let cost = self.cost.source(hop);
        let send_per_link = (bytes as f64 / send_links as f64).round() as u64;
        let recv_per_link = (bytes as f64 / recv_links as f64).round() as u64;
        let send_dur = cost.link_time(send_per_link);
        let recv_dur = cost.link_time(recv_per_link);
        let fabric = cost.fabric_label();
        // Slower side bounds the collective; faster side is held throttled at
        // the bottleneck pace, so both links stay busy for the same window.
        let transfer_dur = send_dur.max(recv_dur);
        let h = hop as usize;
        let start = now.max(s.send_free[h]).max(r.recv_free[h]);
        let end = start + transfer_dur;
        self.groups[send_gid as usize].send_free[h] = end;
        self.groups[recv_gid as usize].recv_free[h] = end;
        // Record the on-wire window (incl. queueing) with both endpoints resolved
        // from the two groups' owners. A logging failure warns but never aborts
        // the transfer — the timing above is already committed.
        if let Some(logger) = self.logger.as_mut() {
            if let Err(e) = logger.record(GpuClusterEntry {
                net_start_ms: start.as_ms(),
                net_end_ms: end.as_ms(),
                src_pool_tag: s.owner_pool_tag,
                src_worker_id: s.owner_worker_id,
                dst_pool_tag: r.owner_pool_tag,
                dst_worker_id: r.owner_worker_id,
                send_gid,
                recv_gid,
                send_count: s.count,
                recv_count: r.count,
                bytes,
                kind,
                tag: tag.to_string(),
                // Coupled transfer: the sender is held for the whole collective,
                // so its link frees at `end` (no early release, unlike a gather).
                send_end_ms: end.as_ms(),
                fabric,
            }) {
                tracing::warn!("gpu_cluster log record failed: {e:#}");
            }
        }
        end
    }

    /// Pull a handed-off request's KV from `source` into `recv_gid`: one
    /// [`Self::submit_transfer`] of `receiver_bytes` from a single sender group,
    /// or one [`Self::submit_gather`] of the slices a pipeline's stages each
    /// hold. Returns when every byte is resident at `recv_gid`.
    pub fn submit_kv_pull(
        &mut self,
        now: Time,
        source: &KvSource,
        recv_gid: u16,
        receiver_bytes: impl FnOnce() -> u64,
        kind: &'static str,
        tag: &str,
    ) -> Time {
        match source {
            KvSource::Group(send_gid) => {
                self.submit_transfer(now, *send_gid, recv_gid, receiver_bytes(), kind, tag)
            }
            KvSource::Slices(slices) => self.submit_gather(now, slices, recv_gid, kind, tag),
        }
    }

    /// Submit a **fan-in gather**: every `(send_gid, bytes)` in `sources` delivers
    /// to `recv_gid` as ONE concurrent collective (e.g. the AFD ffn side pulling
    /// each layer's input from all attn workers at once). Unlike N separate
    /// [`submit_transfer`](Self::submit_transfer) calls — which serialize on the
    /// shared `recv_gid` and pay the wire latency once per source — a gather:
    ///   - pays the per-link latency **once** (`α`, overlapped across all sources);
    ///   - runs the senders **in parallel**, each holding its own send links only
    ///     for its transmission slice (`transfer_time`, latency-stripped), so a
    ///     sender is free for its next push as soon as its bytes are on the wire;
    ///   - drains the **aggregate** byte total across the receiver's links.
    /// Duration = `α + max(slowest sender transmission, receiver aggregate drain)`;
    /// returns the time all bytes are resident at `recv_gid`. A single-source
    /// gather has the same arrival as `submit_transfer` (α + max ≡ link_time), but
    /// frees the sender after its own slice rather than the coupled collective.
    ///
    /// `kind`/`tag` are logged per source over the shared `[start, arrival]` window
    /// (only when a [`NetworkLogger`] is attached; `tag` is cloned per source then).
    pub fn submit_gather(
        &mut self,
        now: Time,
        sources: &[(u16, u64)],
        recv_gid: u16,
        kind: &'static str,
        tag: &str,
    ) -> Time {
        let r = self.groups[recv_gid as usize];
        if r.count == 0 {
            return now;
        }
        // Live sources only: non-empty bytes over a non-empty sender group. The
        // collective can't start until every involved send link AND the recv link
        // is idle. Each source routes on its own (src, recv) hop; `live` carries
        // (send_gid, bytes, send_links, xfer, fabric).
        //
        // `xfer` = each sender's bandwidth-only transmission slice `link_time −
        // α`: the time it actively pushes bits, latency stripped (the collective
        // pays α once, not per sender). It is reused three times below — the
        // send-side bound, `send_free`, and the log row — so it is evaluated ONCE
        // per source. α itself is the precomputed per-hop latency.
        let mut live: Vec<(u16, u64, u16, Time, &'static str)> = Vec::with_capacity(sources.len());
        let mut total_bytes: u64 = 0;
        // Each sender's link (its hop's free-time) must be idle; the receiver's
        // is added once its hop is known.
        let mut start = now;
        // The receiver drains over the inter hop when any source is off-domain
        // (those bytes arrive through its NICs); otherwise over the intra hop.
        let mut recv_hop = Hop::Intra;
        let mut recv_links = r.count;
        let mut alpha = Time::ZERO;
        let mut send_hops: Vec<Hop> = Vec::with_capacity(sources.len());
        for &(sg, bytes) in sources {
            let s = self.groups[sg as usize];
            if bytes == 0 || s.count == 0 {
                continue;
            }
            total_bytes += bytes;
            let (hop, send_links, hop_recv_links) = self.route(&s, &r);
            start = start.max(s.send_free[hop as usize]);
            if hop == Hop::Inter && recv_hop == Hop::Intra {
                recv_hop = Hop::Inter;
                recv_links = hop_recv_links;
            }
            let cost = self.cost.source(hop);
            let hop_alpha = self.hop_latency(hop);
            alpha = alpha.max(hop_alpha);
            let per_link = (bytes as f64 / send_links as f64).round() as u64;
            let xfer =
                Time::from_ms((cost.link_time(per_link).as_ms() - hop_alpha.as_ms()).max(0.0));
            live.push((sg, bytes, s.count, xfer, cost.fabric_label()));
            send_hops.push(hop);
        }
        if live.is_empty() {
            return now;
        }
        let start = start.max(r.recv_free[recv_hop as usize]);
        // Senders push in parallel: the send-side bound is the slowest single
        // sender's transmission slice (each over its own links), NOT the sum.
        let mut send_xfer_max = Time::ZERO;
        for &(_, _, _, xfer, _) in &live {
            send_xfer_max = send_xfer_max.max(xfer);
        }
        // The receiver drains the aggregate byte total across its links.
        let recv_per_link = (total_bytes as f64 / recv_links as f64).round() as u64;
        let recv_xfer = Time::from_ms(
            (self.cost.source(recv_hop).link_time(recv_per_link).as_ms()
                - self.hop_latency(recv_hop).as_ms())
            .max(0.0),
        );
        // Latency paid ONCE for the whole gather (overlapped across sources).
        let arrival = start + alpha + send_xfer_max.max(recv_xfer);
        // Bookkeeping: each sender frees after its own transmission slice (no
        // latency, no coupling to the collective); the receiver is busy until
        // every byte lands (preserves the "recv_free tracks resident time" rule).
        for (&(sg, _, _, xfer, _), &hop) in live.iter().zip(&send_hops) {
            self.groups[sg as usize].send_free[hop as usize] = start + xfer;
        }
        self.groups[recv_gid as usize].recv_free[recv_hop as usize] = arrival;
        // One log row per source over the shared window (resolved endpoints).
        if self.logger.is_some() {
            for &(sg, bytes, count, xfer, fabric) in &live {
                let s = self.groups[sg as usize];
                // Sender frees after its own transmission slice (latency-stripped) —
                // strictly before `arrival`, so the send slice ends inside the
                // collective's window (the overlap `analyze trace` visualizes).
                let send_end = start + xfer;
                let entry = GpuClusterEntry {
                    net_start_ms: start.as_ms(),
                    net_end_ms: arrival.as_ms(),
                    src_pool_tag: s.owner_pool_tag,
                    src_worker_id: s.owner_worker_id,
                    dst_pool_tag: r.owner_pool_tag,
                    dst_worker_id: r.owner_worker_id,
                    send_gid: sg,
                    recv_gid,
                    send_count: count,
                    recv_count: r.count,
                    bytes,
                    kind,
                    tag: tag.to_string(),
                    send_end_ms: send_end.as_ms(),
                    fabric,
                };
                if let Some(logger) = self.logger.as_mut() {
                    if let Err(e) = logger.record(entry) {
                        tracing::warn!("gpu_cluster gather log record failed: {e:#}");
                    }
                }
            }
        }
        arrival
    }
}

impl GpuCluster {
    /// Submit a **fan-out scatter**, the reverse of [`Self::submit_gather`]:
    /// `send_gid` delivers each `(recv_gid, bytes)` slice in `destinations` as
    /// ONE concurrent collective (a PD decode rank writing a session's context
    /// back to a prefill pipeline, each stage receiving its own layers' slice).
    /// Each slice routes on its own (sender, receiver) hop. The collective
    /// starts once the sender and every receiver are idle, pays the per-link
    /// latency once, and lasts `α + max(sender aggregate drain, slowest
    /// receiver's slice)`; returns when every slice is resident. The sender is
    /// busy until then; each receiver only until its own slice has arrived.
    ///
    /// `kind`/`tag` are logged per destination over the shared `[start,
    /// arrival]` window (only when a [`NetworkLogger`] is attached).
    pub fn submit_scatter(
        &mut self,
        now: Time,
        send_gid: u16,
        destinations: &[(u16, u64)],
        kind: &'static str,
        tag: &str,
    ) -> Time {
        let s = self.groups[send_gid as usize];
        if s.count == 0 {
            return now;
        }
        // Live destinations: (recv_gid, bytes, recv_count, xfer, fabric),
        // `xfer` each receiver's latency-stripped ingest of its slice.
        let mut live: Vec<(u16, u64, u16, Time, &'static str)> =
            Vec::with_capacity(destinations.len());
        let mut total_bytes: u64 = 0;
        let mut start = now;
        // The sender drains over the inter hop when any destination is
        // off-domain; otherwise over the intra hop.
        let mut send_hop = Hop::Intra;
        let mut send_links = s.count;
        let mut alpha = Time::ZERO;
        let mut recv_hops: Vec<Hop> = Vec::with_capacity(destinations.len());
        for &(rg, bytes) in destinations {
            let r = self.groups[rg as usize];
            if bytes == 0 || r.count == 0 {
                continue;
            }
            total_bytes += bytes;
            let (hop, hop_send_links, recv_links) = self.route(&s, &r);
            start = start.max(r.recv_free[hop as usize]);
            if hop == Hop::Inter && send_hop == Hop::Intra {
                send_hop = Hop::Inter;
                send_links = hop_send_links;
            }
            let cost = self.cost.source(hop);
            let hop_alpha = self.hop_latency(hop);
            alpha = alpha.max(hop_alpha);
            let per_link = (bytes as f64 / recv_links as f64).round() as u64;
            let xfer =
                Time::from_ms((cost.link_time(per_link).as_ms() - hop_alpha.as_ms()).max(0.0));
            live.push((rg, bytes, r.count, xfer, cost.fabric_label()));
            recv_hops.push(hop);
        }
        if live.is_empty() {
            return now;
        }
        let start = start.max(s.send_free[send_hop as usize]);
        let recv_xfer_max = live
            .iter()
            .map(|&(_, _, _, xfer, _)| xfer)
            .fold(Time::ZERO, Time::max);
        let send_per_link = (total_bytes as f64 / send_links as f64).round() as u64;
        let send_xfer = Time::from_ms(
            (self.cost.source(send_hop).link_time(send_per_link).as_ms()
                - self.hop_latency(send_hop).as_ms())
            .max(0.0),
        );
        let arrival = start + alpha + send_xfer.max(recv_xfer_max);
        self.groups[send_gid as usize].send_free[send_hop as usize] = arrival;
        for (&(rg, _, _, xfer, _), &hop) in live.iter().zip(&recv_hops) {
            self.groups[rg as usize].recv_free[hop as usize] = start + alpha + xfer;
        }
        if self.logger.is_some() {
            for &(rg, bytes, count, _, fabric) in &live {
                let r = self.groups[rg as usize];
                let entry = GpuClusterEntry {
                    net_start_ms: start.as_ms(),
                    net_end_ms: arrival.as_ms(),
                    src_pool_tag: s.owner_pool_tag,
                    src_worker_id: s.owner_worker_id,
                    dst_pool_tag: r.owner_pool_tag,
                    dst_worker_id: r.owner_worker_id,
                    send_gid,
                    recv_gid: rg,
                    send_count: s.count,
                    recv_count: count,
                    bytes,
                    kind,
                    tag: tag.to_string(),
                    send_end_ms: arrival.as_ms(),
                    fabric,
                };
                if let Some(logger) = self.logger.as_mut() {
                    if let Err(e) = logger.record(entry) {
                        tracing::warn!("gpu_cluster scatter log record failed: {e:#}");
                    }
                }
            }
        }
        arrival
    }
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

    /// Submit a transfer with a throwaway `kind`/`tag` (no logger attached).
    fn xfer(c: &mut GpuCluster, now: Time, s: u16, d: u16, bytes: u64) -> Time {
        c.submit_transfer(now, s, d, bytes, "test", "")
    }

    #[test]
    fn recv_leg_dominates_when_fewer_dst_links() {
        // 8 send links vs 2 recv links: recv carries bytes/2 per link → slower.
        let mut c = cluster();
        let s = reg(&mut c, 0, 8);
        let d = reg(&mut c, 8, 2);
        let bytes = 8_000_000u64; // 8 MB
        let end = xfer(&mut c, Time::ZERO, s, d, bytes);
        // send: (8e6/8)/1e6 = 1ms; recv: (8e6/2)/1e6 = 4ms → resident at 4ms.
        assert!((end.as_ms() - 4.0).abs() < 1e-6, "got {}", end.as_ms());
    }

    #[test]
    fn more_links_is_faster_aggregated_bandwidth() {
        let bytes = 8_000_000u64;
        let mut c4 = cluster();
        let s4 = reg(&mut c4, 0, 4);
        let d4 = reg(&mut c4, 4, 4);
        let e4 = xfer(&mut c4, Time::ZERO, s4, d4, bytes);
        let mut c8 = cluster();
        let s8 = reg(&mut c8, 0, 8);
        let d8 = reg(&mut c8, 8, 8);
        let e8 = xfer(&mut c8, Time::ZERO, s8, d8, bytes);
        assert!(
            e8.as_ms() < e4.as_ms(),
            "8 links should beat 4: {} vs {}",
            e8.as_ms(),
            e4.as_ms()
        );
    }

    #[test]
    fn same_group_serializes() {
        // Two back-to-back transfers re-using the same src+dst groups queue up.
        let mut c = cluster();
        let s = reg(&mut c, 0, 1);
        let d = reg(&mut c, 1, 1);
        let bytes = 1_000_000u64; // 1 MB → 1ms on a single link
        let e1 = xfer(&mut c, Time::ZERO, s, d, bytes);
        let e2 = xfer(&mut c, Time::ZERO, s, d, bytes);
        assert!((e1.as_ms() - 1.0).abs() < 1e-6, "first {}", e1.as_ms());
        assert!((e2.as_ms() - 2.0).abs() < 1e-6, "second {}", e2.as_ms());
    }

    #[test]
    fn disjoint_groups_do_not_serialize() {
        let mut c = cluster();
        let s1 = reg(&mut c, 0, 1);
        let d1 = reg(&mut c, 1, 1);
        let s2 = reg(&mut c, 2, 1);
        let d2 = reg(&mut c, 3, 1);
        let bytes = 1_000_000u64;
        let e1 = xfer(&mut c, Time::ZERO, s1, d1, bytes);
        let e2 = xfer(&mut c, Time::ZERO, s2, d2, bytes);
        assert!((e1.as_ms() - 1.0).abs() < 1e-6);
        assert!(
            (e2.as_ms() - 1.0).abs() < 1e-6,
            "disjoint groups should not queue: {}",
            e2.as_ms()
        );
    }

    /// Regression for "fast side held by bottleneck": when the recv side is
    /// slower (fewer links), the sender is throttled to the recv pace and its
    /// `send_free` must reflect the full `max(send_dur, recv_dur)` collective
    /// duration, not just `send_dur`. A subsequent transfer reusing that sender
    /// to a fast receiver must wait for the full collective to finish.
    #[test]
    fn recv_bottleneck_holds_sender_too() {
        let mut c = cluster();
        let s = reg(&mut c, 0, 8); // 8-link sender
        let r_slow = reg(&mut c, 8, 2); // 2-link receiver — bottleneck
        let r_fast = reg(&mut c, 10, 8); // 8-link receiver — fast
                                         // 8MB: send_dur=1ms (8 links), recv_dur=4ms (2 links). collective=4ms.
        let e1 = xfer(&mut c, Time::ZERO, s, r_slow, 8_000_000);
        assert!((e1.as_ms() - 4.0).abs() < 1e-6, "got {}", e1.as_ms());
        // 1MB, symmetric 8-link both sides: send_dur=recv_dur=0.125ms. But the
        // sender was held for the prior collective until t=4. start=4, end=4.125.
        // The previously-decoupled bookkeeping would have set s.send_free to 1
        // (just send_dur of T1), letting T2 start at t=1 — wrong.
        let e2 = xfer(&mut c, Time::ZERO, s, r_fast, 1_000_000);
        assert!(
            (e2.as_ms() - 4.125).abs() < 1e-6,
            "sender should be held by recv bottleneck of T1, got {}",
            e2.as_ms()
        );
    }

    /// Regression for the previously-decoupled legs bug: a sender that's busy
    /// for the next 10 ms must push back the recv side's start (and thus its
    /// bookkeeping), even when the receiver's recv link was free at `now`.
    #[test]
    fn send_busy_blocks_recv_start_and_bookkeeping() {
        let mut c = cluster();
        // Three sender groups (each 1 link) + one receiver group (1 link); the
        // sender groups are disjoint, the receiver is shared so we can probe
        // its recv_free bookkeeping.
        let s_busy = reg(&mut c, 0, 1);
        let d_far = reg(&mut c, 5, 1);
        let d_probe = reg(&mut c, 4, 1);
        let s_disjoint = reg(&mut c, 2, 1);
        // Pre-occupy the busy sender out to t=10ms via a 10MB transfer.
        let _pre = xfer(&mut c, Time::ZERO, s_busy, d_far, 10_000_000);
        // 1MB transfer from the busy sender to d_probe. Receiver was idle but
        // sender's send_free=10 → start=10, end=11.
        let end = xfer(&mut c, Time::ZERO, s_busy, d_probe, 1_000_000);
        assert!((end.as_ms() - 11.0).abs() < 1e-6, "got {}", end.as_ms());
        // d_probe.recv_free should now be 11. A subsequent transfer from a
        // disjoint sender into d_probe must therefore wait until t=11, not t=0.
        let end2 = xfer(&mut c, Time::ZERO, s_disjoint, d_probe, 1_000_000);
        assert!(
            (end2.as_ms() - 12.0).abs() < 1e-6,
            "recv group's recv_free should track the coupled end, got {}",
            end2.as_ms()
        );
    }

    /// Multi-source gather with a throwaway kind/tag (no logger).
    fn gather(c: &mut GpuCluster, now: Time, sources: &[(u16, u64)], d: u16) -> Time {
        c.submit_gather(now, sources, d, "test", "")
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
        let end = gather(&mut c, Time::ZERO, &[(sa, 2_000_000), (sb, 6_000_000)], d);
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
        let end = gather(&mut c, Time::ZERO, &srcs, d);
        assert!((end.as_ms() - 2.0).abs() < 1e-6, "got {}", end.as_ms());
    }

    #[test]
    fn gather_frees_each_sender_after_its_own_slice() {
        // A=2MB, B=6MB, 1-link each, into a 2-link receiver (collective ends at
        // 6ms). A's send link must free after its OWN 2ms transmission, not the
        // 6ms collective: a follow-up 1MB transfer from A (1-link → 1ms) to a
        // fast idle receiver therefore starts at t=2 and ends at t=3.
        let mut c = cluster();
        let sa = reg(&mut c, 0, 1);
        let sb = reg(&mut c, 1, 1);
        let d = reg(&mut c, 2, 2);
        let fast = reg(&mut c, 4, 1);
        let _ = gather(&mut c, Time::ZERO, &[(sa, 2_000_000), (sb, 6_000_000)], d);
        let end = xfer(&mut c, Time::ZERO, sa, fast, 1_000_000);
        assert!(
            (end.as_ms() - 3.0).abs() < 1e-6,
            "A should free at 2ms, got end {}",
            end.as_ms()
        );
    }

    #[test]
    fn gather_single_source_matches_transfer_arrival() {
        // One source, 4-link sender → 2-link receiver, 8MB. send 8MB/4=2ms, recv
        // 8MB/2=4ms → arrival 4ms — identical to the equivalent submit_transfer
        // (α + max(a−α, b−α) ≡ max(a, b); α=0 here anyway).
        let mut c = cluster();
        let s = reg(&mut c, 0, 4);
        let d = reg(&mut c, 4, 2);
        let g = gather(&mut c, Time::ZERO, &[(s, 8_000_000)], d);
        assert!((g.as_ms() - 4.0).abs() < 1e-6, "got {}", g.as_ms());
    }

    #[test]
    fn scatter_drains_the_sender_and_frees_each_receiver_after_its_slice() {
        // A 2-link sender scatters 2MB and 6MB to two 1-link receivers. Each
        // receiver ingests its slice in parallel (2ms, 6ms); the sender drains
        // the 8MB aggregate over 2 links = 4ms → arrival = max(4, 6) = 6ms.
        // Receiver A frees at 2ms: a follow-up 1MB transfer into it from an idle
        // sender ends at 3ms; the sender stays busy until 6ms.
        let mut c = cluster();
        let s = reg(&mut c, 0, 2);
        let ra = reg(&mut c, 2, 1);
        let rb = reg(&mut c, 3, 1);
        let other = reg(&mut c, 4, 1);
        let end = c.submit_scatter(
            Time::ZERO,
            s,
            &[(ra, 2_000_000), (rb, 6_000_000)],
            "test",
            "",
        );
        assert!((end.as_ms() - 6.0).abs() < 1e-6, "got {}", end.as_ms());
        let into_a = xfer(&mut c, Time::ZERO, other, ra, 1_000_000);
        assert!(
            (into_a.as_ms() - 3.0).abs() < 1e-6,
            "got {}",
            into_a.as_ms()
        );
        let from_s = xfer(&mut c, Time::ZERO, s, other, 2_000_000);
        assert!(
            (from_s.as_ms() - 8.0).abs() < 1e-6,
            "got {}",
            from_s.as_ms()
        );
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
        let intra = xfer(&mut c, Time::ZERO, a, b, bytes);
        assert!(
            (intra.as_ms() - 0.1).abs() < 1e-9,
            "intra {}",
            intra.as_ms()
        );
        // Cross domain on a's NICs, which the NVLink send did not occupy:
        // 1 MB / 1 GB/s = 1 ms from t=0.
        let inter = xfer(&mut c, Time::ZERO, a, d, bytes);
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
        let e = xfer(&mut c, Time::ZERO, span, inside, 8_000_000);
        assert!((e.as_ms() - 2.0).abs() < 1e-9, "span {}", e.as_ms());
        let g = xfer(&mut c, Time::ZERO, ghost_a, ghost_b, 1_000_000);
        assert!((g.as_ms() - 1.0).abs() < 1e-9, "unallocated {}", g.as_ms());
    }

    #[test]
    fn uniform_cost_ignores_domains() {
        // The single-source cluster prices a same-domain pair like any other.
        let mut c = cluster(); // 1 GB/s
        c.allocate(0, 0, 8, "NVIDIA B200", "x");
        let a = reg(&mut c, 0, 4);
        let b = reg(&mut c, 4, 4);
        let e = xfer(&mut c, Time::ZERO, a, b, 4_000_000);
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
        let e = xfer(&mut c, Time::ZERO, a, b, 8_000_000);
        assert!((e.as_ms() - 4.0).abs() < 1e-9, "inter {}", e.as_ms());
        // Spanning sender has min(16, 2×3) = 6 links, receiver 2: 12 MB / 2 = 6 ms
        // (both groups are fresh, so it starts at 0).
        let w = xfer(&mut c, Time::ZERO, wide, c2, 12_000_000);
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
        let end = gather(
            &mut c,
            Time::ZERO,
            &[(near, 1_000_000), (far, 1_000_000)],
            d,
        );
        assert!((end.as_ms() - 2.0).abs() < 1e-9, "got {}", end.as_ms());
        // All-near gather drains intra: two near sources into a fresh receiver.
        let d2 = reg(&mut c, 2, 1);
        let near2 = reg(&mut c, 3, 1);
        let near3 = reg(&mut c, 4, 1);
        let end2 = gather(
            &mut c,
            Time::ZERO,
            &[(near2, 1_000_000), (near3, 1_000_000)],
            d2,
        );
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
        xfer(&mut c, Time::ZERO, a, b, 1_000);
        xfer(&mut c, Time::ZERO, a, d, 1_000);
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
    fn nvlink_and_nic_queues_are_independent() {
        // A long inter-domain send from `a` must not delay `a`'s NVLink send to
        // a same-domain peer started at the same time, and vice versa.
        let mut c = fabric_cluster(by_domain());
        c.allocate(0, 0, 16, "NVIDIA B200", "x");
        let a = reg(&mut c, 0, 1); // domain 0
        let near = reg(&mut c, 1, 1); // domain 0
        let far = reg(&mut c, 8, 1); // domain 1

        // Inter at 1 GB/s: 10 MB = 10 ms.
        let inter = xfer(&mut c, Time::ZERO, a, far, 10_000_000);
        assert!(
            (inter.as_ms() - 10.0).abs() < 1e-9,
            "inter {}",
            inter.as_ms()
        );
        // Intra at 10 GB/s: 1 MB = 0.1 ms, starting at 0, not after 10 ms.
        let intra = xfer(&mut c, Time::ZERO, a, near, 1_000_000);
        assert!(
            (intra.as_ms() - 0.1).abs() < 1e-9,
            "intra {}",
            intra.as_ms()
        );
        // A second inter send from `a` still queues behind the first.
        let inter2 = xfer(&mut c, Time::ZERO, a, far, 1_000_000);
        assert!(
            (inter2.as_ms() - 11.0).abs() < 1e-9,
            "inter2 {}",
            inter2.as_ms()
        );
    }
}
