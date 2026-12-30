//! Structured run config (L7 assembly).
//!
//! These are the top-level types a concrete config file deserializes into, and
//! the run-global specs they embed. They live with the deployment layer because
//! their whole job is to compose the lower layers: `RunConfig` dispatches on the
//! `deployment` tag, each per-deployment config fixes which pool *roles* exist
//! and instantiates [`PoolSpec`](crate::orchestrator::PoolSpec) with that role's
//! contract-class arch (L4) + worker (L5) selectors.
//!
//! The launcher expands sweeps + fills defaults, then writes ONE fully-concrete
//! config file per run; the Rust binary only reads that concrete config. So
//! these types carry NO `#[serde(default)]` for valued params (defaults live in
//! each layer's launcher schema, filled by the launcher) — every such field is
//! required. Genuinely-omittable fields (`num_layers`) are
//! `Option` with `#[serde(default)]` (absence = None).
//!
//! Shape: `deployment` tag → per-deployment config → `pools: { <role>: pool }` →
//! `groups: [...]` → each group has `gpu`/`replicas` + an arch + a worker tagged
//! enum. `model_config` + dims live inside the arch tag (§4); only `workload` /
//! `io` are run-global.

use serde::Deserialize;
use std::collections::HashMap;
use std::num::NonZeroU32;
use std::path::PathBuf;

use schema_derive::ParamStruct;

use crate::arch_selector::config::{AttnArchSel, FfnArchSel, IterArchSel};
use crate::log::CostLogPolicy;
use crate::orchestrator::{GroupSpec, PoolSpec};
use crate::worker::{AttnWorkerSel, FfnWorkerSel, IterWorkerSel};

/// User-configurable per-kernel backend overrides, `pool → role → backends`.
///
/// Outer key = pool name (`main` / `attn` / `ffn` / `prefill` / `decode`); inner
/// key = a kernel's dotted role `name` (pool prefix stripped, e.g.
/// `afd.moe_expert_compute.gate_up`); value = the candidate backend list that
/// replaces that kernel's arch const-default (best-of-N still picks the fastest).
/// The launcher fills this from the preset's `backends_file` (a normal sweep
/// variable), and each deployment's `build` scopes one pool's submap onto the
/// bridge via [`PerfApiBridge::with_backend_overrides`] while that pool's model
/// builds. Absent (the default) = every kernel keeps its arch-declared backends.
///
/// [`PerfApiBridge::with_backend_overrides`]: kernel::PerfApiBridge::with_backend_overrides
pub type BackendOverrides = HashMap<String, HashMap<String, Vec<String>>>;

/// Log verbosity. Closed set → serde enum (lowercase matches the wire spelling).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LogLevel {
    Trace,
    Debug,
    Info,
    Warn,
    Error,
}

/// Run-global workload / trace inputs.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
#[serde(deny_unknown_fields)]
pub struct WorkloadSpec {
    /// Trace CSV files to simulate (runs sequentially).
    pub trace_files: Vec<PathBuf>,
    /// Complete format of every file in `trace_files`. The format fixes both
    /// the request family and its physical row representation; neither is
    /// inferred from the header or supplied as a second selector.
    #[param(choices = crate::sim::InputFileFormat::CHOICES)]
    pub input_file_format: String,
    /// Cross-cutting disciplines those files also carry (`session`, `slo`,
    /// `speculative`). Each adds its own required columns to the expected set.
    #[serde(default)]
    #[param(choices = crate::sim::TraceTag::CHOICES)]
    pub input_file_tags: Vec<String>,
    /// Simulation duration (ms); minimum window when run_to_end is set.
    #[param(default = 5000.0)]
    pub duration_ms: f64,
    /// Keep ticking past duration_ms until every request completes.
    pub run_to_end: bool,
    /// Request arrival rate (requests/s). Read by `open_loop`; ignored by
    /// `closed_loop`.
    #[param(default = 10.0)]
    pub request_rate: f64,
    /// Cap on active top-level units. A unit is a *session* when rounds are
    /// chained and a request otherwise, so a session holds its slot across
    /// every round and tool wait until its last round completes — mirroring the
    /// alignment load-generator's --max-concurrency (a tokio Semaphore of N
    /// permits acquired *after* arrival, held until completion). Composes with
    /// either arrival mode; omit for no cap.
    #[serde(default)]
    pub max_concurrency: Option<u32>,
    /// FIFO workers that render and tokenize independent text requests
    /// after the client acquires a `max_concurrency` permit. Omit to bypass
    /// this step.
    #[serde(default)]
    pub frontend_workers: Option<u32>,
    /// Front-end time per request (ms), on top of the per-token cost.
    #[serde(default)]
    #[param(default = 0.0)]
    pub frontend_fixed_ms: f64,
    /// Front-end time per prompt token (µs), counting `input_len + prefix_len`.
    #[serde(default)]
    #[param(default = 0.0)]
    pub frontend_us_per_prompt_token: f64,
    /// AIPerf agentic-replay idle cap per session tree (s): while nothing of a
    /// tree is in flight, its pending waits shift so it idles at most this
    /// long (`trace_idle_gap_cap_seconds`, 300 in the agentx scenario). A tree
    /// is a session with every session it spawned (`dependency` tag); without
    /// the tag each session is its own tree, so on one-stream sessions this
    /// clips every tool wait at the cap. Needs a trace with sessions (an error
    /// otherwise). Omit for none.
    #[serde(default)]
    pub tree_idle_cap_s: Option<f64>,
    /// AIPerf's system idle cap (s): while nothing at all is in flight, every
    /// pending wait shifts so the system idles at most this long
    /// (`system_idle_gap_cap_seconds`, 10 in the agentx scenario). Needs a
    /// trace with sessions (an error otherwise). Omit for none.
    #[serde(default)]
    pub system_idle_cap_s: Option<f64>,
    /// Replay the trace this many times. Every copy of a session tree (a
    /// session with every session it spawned; a session alone without the
    /// `dependency` tag; a row without a session) gets its own request and
    /// session ids (copy k > 0 appends `#k` to the source ids), and its
    /// `spawned_by`, `depends_on` and `prefix_from` references point into the
    /// same copy. Copies follow one another in trace order, each arrival
    /// timeline shifted past the previous one (period = last arrival + mean
    /// gap between tree arrivals). 1 = the trace as written.
    #[serde(default = "default_trace_repeat")]
    #[param(default = 1)]
    pub trace_repeat: u32,
    /// Shuffle the replayed trees (all `trace_repeat` copies together) with
    /// this seed: the permutation of Python's `random.Random(seed).shuffle`
    /// over the trees in copy-major order, so a closed-loop run admits a mix
    /// of the trace's trees from the start rather than its file order. Each
    /// tree keeps its rows together and in order; tree arrivals are then
    /// reassigned by position from the sorted original arrivals, repeated
    /// with the same period. Omit to keep trace order.
    #[serde(default)]
    pub trace_shuffle_seed: Option<u64>,
    /// When a new top-level unit becomes eligible: `trace_timed` replays the
    /// trace's own arrival timeline, `saturated` makes every unit eligible at
    /// once. Independent of `max_concurrency`, which caps how many may be
    /// active. A trace with sessions chains their rounds: a later round waits
    /// for its predecessor plus its `tool_wait_after_ms`, and a unit is a
    /// session; without sessions a unit is a request.
    #[param(choices = crate::sim::ArrivalMode::CONFIG_CHOICES)]
    pub arrival_mode: String,
    /// Fixed simulation tick step (µs) — the time quantum the loop advances by
    /// each iteration. Finer ticks mean less TTFT/TPOT quantization (and smaller
    /// inter-slice gaps in the trace) at ~no throughput cost, since per-tick work
    /// is O(events), not O(ticks). Omit to keep the 100 µs default; `TickCfg`
    /// clamps 0 → 1 µs so this can never stall the loop.
    #[serde(default = "default_tick_dt_us")]
    #[param(default = 100)]
    pub tick_dt_us: u64,
}

/// serde fallback for `tick_dt_us`: 100 µs matches the historical hardcoded tick,
/// so presets/fixtures that omit the field keep their prior behavior. The
/// launcher still emits the schema default explicitly (see `#[param]` above).
fn default_tick_dt_us() -> u64 {
    100
}

/// serde fallback for `trace_repeat`: the trace once, as written.
fn default_trace_repeat() -> u32 {
    1
}

fn default_kv_log_stride() -> u32 {
    8
}

/// Stage timelines are part of the normal request-level diagnostics. Keep the
/// serde fallback aligned with the launcher's emitted default.
fn default_log_stage_transitions() -> bool {
    true
}

/// Run-global output location + logging controls.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
#[serde(deny_unknown_fields)]
pub struct IoSpec {
    /// Directory for this run's logs / parquet outputs.
    #[param(default = "logs")]
    pub log_dir: PathBuf,
    /// Log verbosity.
    #[param(string, default = "info", choices = LOG_LEVEL_CHOICES)]
    pub log_level: LogLevel,
    /// Record + persist the full per-token `output_token_times` array on each
    /// `request_slo` row (enables the analyzer's `slo-detailed` ITL metric). OFF
    /// by default: building that per-token array on the sim hot path is the
    /// single largest cost on high-throughput runs (a scattered write per token
    /// per request), and the per-request scalars feeding `slo-general` (ttft,
    /// tpot mean, last_token_time → E2E) are derived without it. When off, the
    /// worker neither allocates nor appends the array. Turn on only when
    /// per-token granularity (ITL) is actually needed.
    pub log_output_token_times: bool,
    /// Record + persist the per-request stage/location transition timeline on
    /// each `request_slo` row (the stage list columns): every time a request
    /// moves between queues/workers, one `(time, code, pool_id, worker_id)`
    /// event is appended. ON by default; disable it explicitly when the timeline
    /// allocation/append cost is not wanted. Codes decode
    /// to `"category:detail"` names via the per-deployment table in `run_meta.json`.
    /// Genuinely omittable (absent = true), so it carries `serde`/`param`
    /// defaults rather than the required-field treatment.
    #[serde(default = "default_log_stage_transitions")]
    #[param(default = true)]
    pub log_stage_transitions: bool,
    /// The per-worker `KvSampler` emits one `kv_snapshot` occupancy row every
    /// `kv_log_stride` per-iteration submits (running-max throttle). Genuinely
    /// omittable — absent = 8 — so, like `tick_dt_us`, it carries a `serde` default
    /// (Rust-side) plus a `param` default (launcher schema), rather than the
    /// required-field treatment the other IO params get.
    #[serde(default = "default_kv_log_stride")]
    #[param(default = 8)]
    pub kv_log_stride: u32,
    /// How many iterations write a `raw/cost_log` row (the per-kernel slot
    /// breakdown behind the analyzer's kernel subjects): `full` logs every
    /// iteration, `stride` logs one iteration in `cost_log_stride_iterations`,
    /// `off` writes no `cost_log`. The cost log is the largest output of a
    /// long run (~1 GB per simulated hour at high concurrency) and writing it
    /// is a large share of sim wall time, so sweeps that read only request
    /// metrics can sample or drop it. The simulated timeline is the same in
    /// every mode. Absent = `full`.
    #[serde(default)]
    #[param(string, default = "full", choices = COST_LOG_MODE_CHOICES)]
    pub cost_log_mode: CostLogMode,
    /// Under `cost_log_mode: stride`, log the iterations whose `iter_id` is a
    /// multiple of this (required there, ≥ 1); must be absent otherwise.
    #[serde(default)]
    pub cost_log_stride_iterations: Option<u32>,
}

/// Which iterations write a `cost_log` row. Closed set → serde enum; the
/// stride width lives in [`IoSpec::cost_log_stride_iterations`] and the
/// validated pair in [`CostLogPolicy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CostLogMode {
    #[default]
    Full,
    Stride,
    Off,
}

impl IoSpec {
    /// The validated cost-log policy: `stride` needs a positive
    /// `cost_log_stride_iterations`, and the other modes must not set one.
    pub fn cost_log_policy(&self) -> anyhow::Result<CostLogPolicy> {
        match (self.cost_log_mode, self.cost_log_stride_iterations) {
            (CostLogMode::Full, None) => Ok(CostLogPolicy::Full),
            (CostLogMode::Off, None) => Ok(CostLogPolicy::Off),
            (CostLogMode::Stride, Some(iterations)) => NonZeroU32::new(iterations)
                .map(|iterations| CostLogPolicy::Stride { iterations })
                .ok_or_else(|| anyhow::anyhow!("io.cost_log_stride_iterations must be at least 1")),
            (CostLogMode::Stride, None) => Err(anyhow::anyhow!(
                "io.cost_log_mode: stride needs io.cost_log_stride_iterations"
            )),
            (mode, Some(_)) => Err(anyhow::anyhow!(
                "io.cost_log_stride_iterations applies only to cost_log_mode: stride, not {}",
                mode.as_str()
            )),
        }
    }
}

impl CostLogMode {
    pub fn as_str(self) -> &'static str {
        match self {
            CostLogMode::Full => "full",
            CostLogMode::Stride => "stride",
            CostLogMode::Off => "off",
        }
    }
}

/// Standalone prediction supplies these build inputs directly. In a simulation
/// the worker supplies them, including for models with engine-specific names.
pub(crate) fn worker_limit(name: &str) -> Option<&'static str> {
    match name {
        "max_num_batched_tokens" | "max_batch_tokens" | "rank_token_budget" | "chunked_prefill_size" => Some("max_batch_tokens"),
        "max_num_seqs" | "max_requests" | "max_running_requests" => Some("max_num_seqs"),
        _ => None,
    }
}

/// Bind the worker's limits before constructing a selector. This also covers
/// commands that inspect weights or KV without building a running worker.
fn iter_pool<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<PoolSpec<IterArchSel, IterWorkerSel>, D::Error> {
    use serde::de::Error;
    let pool = PoolSpec::<serde_json::Value, IterWorkerSel>::deserialize(deserializer)?;
    let mut groups = Vec::with_capacity(pool.groups.len());
    for GroupSpec { gpu, replicas, mut arch, worker } in pool.groups {
        if worker.max_num_seqs() == Some(0) {
            return Err(D::Error::custom("worker.max_num_seqs must be positive"));
        }
        if let Some((tag, params)) = IterArchSel::SCHEMA.iter().find(|(tag, _)| arch["type"] == *tag) {
            for param in *params {
                let Some(key) = worker_limit(param.name) else { continue };
                if arch.get(param.name).is_some() {
                    return Err(D::Error::custom(format!("move arch.{} to worker.{key}", param.name)));
                }
                let value = match key {
                    "max_batch_tokens" => worker.max_batch_tokens(),
                    _ => worker.max_num_seqs(),
                };
                if let Some(limit) = value {
                    arch[param.name] = limit.into();
                } else if param.is_required() {
                    return Err(D::Error::custom(format!("{tag} requires worker.{key}")));
                }
            }
        }
        let arch = serde_json::from_value(arch).map_err(D::Error::custom)?;
        // The official DCP8 graph has exactly one request slot.
        if matches!(arch, IterArchSel::MinimaxM4OfficialDcp8(_)) && worker.max_num_seqs() != Some(1) {
            return Err(D::Error::custom("minimax_m4_official_dcp8 requires worker.max_num_seqs = 1"));
        }
        groups.push(GroupSpec { gpu, replicas, arch, worker });
    }
    Ok(PoolSpec { placement: pool.placement, groups })
}

/// Top-level config, dispatched on the `deployment` tag.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "deployment", rename_all = "snake_case")]
pub enum RunConfig {
    Unified(UnifiedConfig),
    Pd(PdConfig),
    Afd(AfdConfig),
    Pp(PpConfig),
}

impl RunConfig {
    pub fn workload(&self) -> &WorkloadSpec {
        match self {
            RunConfig::Unified(c) => &c.workload,
            RunConfig::Pd(c) => &c.workload,
            RunConfig::Afd(c) => &c.workload,
            RunConfig::Pp(c) => &c.workload,
        }
    }

    pub fn io(&self) -> &IoSpec {
        match self {
            RunConfig::Unified(c) => &c.io,
            RunConfig::Pd(c) => &c.io,
            RunConfig::Afd(c) => &c.io,
            RunConfig::Pp(c) => &c.io,
        }
    }

    pub fn io_mut(&mut self) -> &mut IoSpec {
        match self {
            RunConfig::Unified(c) => &mut c.io,
            RunConfig::Pd(c) => &mut c.io,
            RunConfig::Afd(c) => &mut c.io,
            RunConfig::Pp(c) => &mut c.io,
        }
    }

    /// Point `log_dir` at a fresh temporary directory, removed when the returned
    /// guard drops: for a command that builds the flow without simulating (cache
    /// fill, dry run, KV report, backend enumeration). Building workers opens
    /// their `cost_log` streams, or removes an earlier run's files when cost
    /// logging is off, so building against the run's own `log_dir` would clear
    /// the evidence of the simulation that wrote it.
    pub fn log_to_scratch(&mut self) -> std::io::Result<tempfile::TempDir> {
        let scratch = tempfile::tempdir()?;
        self.io_mut().log_dir = scratch.path().to_owned();
        Ok(scratch)
    }

    /// The per-deployment stage vocabulary (`code → "category:detail"` names) written
    /// into `run_meta.json` so the analyzer can decode the `request_slo`
    /// stage-transition codes.
    pub fn stage_vocab(&self) -> common::StageVocab {
        match self {
            RunConfig::Unified(_) => common::UnifiedStage::VOCAB,
            RunConfig::Pd(_) => common::PdStage::VOCAB,
            RunConfig::Afd(_) => common::AfdStage::VOCAB,
            RunConfig::Pp(_) => common::PpStage::VOCAB,
        }
    }
}

// ── per-deployment configs + their fixed-role pool maps ─────────────────────

#[derive(Debug, Clone, Deserialize)]
pub struct UnifiedConfig {
    pub workload: WorkloadSpec,
    pub io: IoSpec,
    pub pools: UnifiedPools,
    /// Per-kernel backend overrides (see [`BackendOverrides`]). Genuinely
    /// optional — absent = no overrides — so it carries a serde default rather
    /// than the required-field treatment the valued params get.
    #[serde(default)]
    pub backends: BackendOverrides,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UnifiedPools {
    #[serde(deserialize_with = "iter_pool")]
    pub main: PoolSpec<IterArchSel, IterWorkerSel>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PdConfig {
    pub workload: WorkloadSpec,
    pub io: IoSpec,
    pub pools: PdPools,
    /// Per-kernel backend overrides (see [`BackendOverrides`]); absent = none.
    #[serde(default)]
    pub backends: BackendOverrides,
    /// Where the GPUs sit and what links them. Absent = [`NetworkSpec::default`]:
    /// domains packed in GPU order, infiniband between them.
    #[serde(default)]
    pub network: Option<NetworkSpec>,
}

/// A deployment's cluster network: GPUs in one NVLink domain move data on the
/// profiled NVLink curve, GPUs in different domains on `inter_fabric`'s.
#[derive(Debug, Clone, Deserialize, ParamStruct)]
#[serde(deny_unknown_fields)]
pub struct NetworkSpec {
    /// The fabric between NVLink domains.
    #[serde(default = "default_inter_fabric")]
    #[param(string, default = "infiniband", choices = INTER_FABRIC_CHOICES)]
    pub inter_fabric: common::Fabric,
    /// NICs per NVLink domain for inter-domain traffic. Absent = one per GPU.
    #[serde(default)]
    pub nics_per_domain: Option<u16>,
    /// The NVLink domain of each GPU, by global id (the prefill pool's GPUs
    /// first, then the decode pool's). Empty = packed: GPUs fill domains of the
    /// GPU type's `nvl_domain_size` in id order.
    #[serde(default)]
    pub nvl_domains: Vec<u16>,
    /// The GPU type whose measured `p2p_inter` rows price the link between
    /// NVLink domains. Absent = the deployment's own GPU. Another GPU is an
    /// explicit proxy for a GPU type whose inter-node link has no measurement
    /// but whose nodes carry the same NICs (e.g. `NVIDIA H200` for B200 nodes
    /// with the same one 400G ConnectX-7 per GPU); every proxied transfer row
    /// in `raw/gpu_cluster.parquet` reads `<inter_fabric>@<this GPU>`.
    #[serde(default)]
    pub inter_profile_gpu: Option<String>,
    /// How a PD pull / write-back between a pipeline's stages and a decode
    /// rank in another NVLink domain crosses it: `rail-balanced` (default;
    /// stage `i` on the decode replica's rank `(owner + i) mod D`'s own NIC,
    /// plus an NVLink hop to the owner rank) or `owner` (every stage on the
    /// owner rank's NIC). Same-domain transfers are unaffected.
    #[serde(default)]
    #[param(string, default = "rail-balanced", choices = crate::worker::gpu_cluster::PD_TRANSFER_CHOICES)]
    pub pd_transfer: crate::worker::PdTransfer,
}

fn default_inter_fabric() -> common::Fabric {
    common::Fabric::Infiniband
}

impl Default for NetworkSpec {
    fn default() -> Self {
        Self {
            inter_fabric: default_inter_fabric(),
            nics_per_domain: None,
            nvl_domains: Vec::new(),
            inter_profile_gpu: None,
            pd_transfer: crate::worker::PdTransfer::default(),
        }
    }
}

impl NetworkSpec {
    /// How many NVLink domains `gpus` GPUs of `gpu_name` span under this
    /// placement.
    pub fn domains(&self, gpu_name: &str, gpus: usize) -> anyhow::Result<usize> {
        if self.nvl_domains.is_empty() {
            let size = common::gpu::nvl_domain_size(gpu_name)
                .unwrap_or(1)
                .max(1) as usize;
            return Ok(gpus.div_ceil(size));
        }
        anyhow::ensure!(
            self.nvl_domains.len() == gpus,
            "network.nvl_domains lists {} GPUs; the deployment allocates {gpus}",
            self.nvl_domains.len()
        );
        let mut domains = self.nvl_domains.clone();
        domains.sort_unstable();
        domains.dedup();
        Ok(domains.len())
    }

    /// The cluster network for `gpus` GPUs of `gpu_name`, on its profiled
    /// transfer curves: NVLink inside a domain, `inter_fabric` across domains.
    /// GPUs that all fit one domain need no inter curve, so none is built.
    pub fn cluster_network(
        &self,
        name: &str,
        gpu_name: &str,
        gpus: usize,
        bridge: &kernel::PerfApiBridge,
    ) -> anyhow::Result<crate::worker::ClusterNetwork> {
        if let Some(nics) = self.nics_per_domain {
            anyhow::ensure!(nics > 0, "network.nics_per_domain must be at least 1");
        }
        if let Some(proxy) = self.inter_profile_gpu.as_deref() {
            anyhow::ensure!(
                common::gpu::compute_capability(proxy).is_some(),
                "network.inter_profile_gpu {proxy:?} is not a GPU in gpu/spec.json"
            );
        }
        let mut network = if self.domains(gpu_name, gpus)? <= 1 {
            crate::worker::ClusterNetwork::profiled_within_domain(
                name,
                gpu_name,
                bridge,
            )?
        } else {
            if let Some(proxy) = self.inter_profile_gpu.as_deref().filter(|p| *p != gpu_name) {
                tracing::info!(
                    "network: inter-domain link of {gpu_name} priced on {proxy}'s measured \
                     p2p_inter ({}) curve (explicit proxy, network.inter_profile_gpu)",
                    self.inter_fabric.as_str()
                );
            }
            crate::worker::ClusterNetwork::profiled(
                name,
                gpu_name,
                self.inter_fabric,
                self.inter_profile_gpu.as_deref(),
                bridge,
            )?
        };
        if let Some(nics) = self.nics_per_domain {
            network = network.with_nics_per_domain(nics);
        }
        network = network.with_pd_transfer(self.pd_transfer);
        if !self.nvl_domains.is_empty() {
            network = network.with_placement(crate::worker::NvlPlacement::Explicit(
                self.nvl_domains.clone(),
            ));
        }
        Ok(network)
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PdPools {
    #[serde(deserialize_with = "iter_pool")]
    pub prefill: PoolSpec<IterArchSel, IterWorkerSel>,
    #[serde(deserialize_with = "iter_pool")]
    pub decode: PoolSpec<IterArchSel, IterWorkerSel>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PpConfig {
    pub workload: WorkloadSpec,
    pub io: IoSpec,
    pub pools: PpPools,
    /// Per-kernel backend overrides (see [`BackendOverrides`]); absent = none.
    #[serde(default)]
    pub backends: BackendOverrides,
}

/// One pool whose workers are the stages of `replicas` pipelines.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PpPools {
    #[serde(deserialize_with = "iter_pool")]
    pub stage: PoolSpec<IterArchSel, IterWorkerSel>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AfdConfig {
    pub workload: WorkloadSpec,
    pub io: IoSpec,
    pub pools: AfdPools,
    /// Per-kernel backend overrides (see [`BackendOverrides`]); absent = none.
    #[serde(default)]
    pub backends: BackendOverrides,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AfdPools {
    pub attn: PoolSpec<AttnArchSel, AttnWorkerSel>,
    pub ffn: PoolSpec<FfnArchSel, FfnWorkerSel>,
}

// ── launcher schema choices (closed-set enums; the rest is field-derived) ────

const LOG_LEVEL_CHOICES: [&str; 5] = ["trace", "debug", "info", "warn", "error"];
const COST_LOG_MODE_CHOICES: [&str; 3] = ["full", "stride", "off"];
const INTER_FABRIC_CHOICES: [&str; 4] = ["infiniband", "roce", "ethernet", "pcie"];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::llama3::archs::{Llama3DenseTp, Llama3DpAttnTpFfn};
    use crate::models::qwen3_moe::archs::{Qwen3AttnTp, Qwen3FfnMoe};
    use crate::orchestrator::PlacementPolicy;

    // A complete unified config (launcher writes complete configs — no defaults
    // applied by serde). Exercises: deployment tag dispatch, pools→groups, the
    // arch tagged enum, and the flatten(ModelSpec)+internally-tagged interaction
    // (G8) — model_config sits flat alongside tp_size under `arch`.
    const UNIFIED_YAML: &str = r#"
deployment: unified
workload: { trace_files: ["trace/smoke.csv"], input_file_format: text-generation-independent, arrival_mode: trace_timed, duration_ms: 5000.0, run_to_end: true, request_rate: 10.0 }
io: { log_dir: "logs/smoke", log_level: info, log_output_token_times: false }
pools:
  main:
    placement: least-queued
    groups:
      - gpu: "NVIDIA H200"
        replicas: 1
        arch: { type: llama3_dense_tp, model_config: "model/config/llama3_8b.json", fp8: false, tp_size: 4 }
        worker: { type: whole_prompt, attn_gpu_memory_gb: 80.0 }
"#;

    #[test]
    fn a_scratch_log_dir_leaves_the_runs_own_dir_and_goes_with_its_guard() {
        let mut cfg: RunConfig = serde_yaml::from_str(UNIFIED_YAML).expect("parse unified yaml");
        let scratch = cfg.log_to_scratch().expect("scratch dir");
        let dir = cfg.io().log_dir.clone();
        assert_ne!(dir, std::path::PathBuf::from("logs/smoke"));
        assert_eq!(dir, scratch.path());
        assert!(dir.is_dir());
        drop(scratch);
        assert!(!dir.exists());
    }

    #[test]
    fn unified_yaml_roundtrip() {
        let cfg: RunConfig = serde_yaml::from_str(UNIFIED_YAML).expect("parse unified yaml");
        let RunConfig::Unified(u) = &cfg else {
            panic!("expected unified");
        };
        assert_eq!(u.pools.main.placement, PlacementPolicy::LeastQueued);
        assert_eq!(u.pools.main.groups.len(), 1);
        let g = &u.pools.main.groups[0];
        assert_eq!(g.gpu, "NVIDIA H200");
        assert_eq!(g.replicas, 1);
        // G8: flatten(ModelSpec) + internally-tagged enum — both model_config and
        // tp_size resolved under the same `arch` map.
        match &g.arch {
            IterArchSel::Llama3DenseTp(Llama3DenseTp { model, tp_size }) => {
                assert_eq!(model.model_config, "model/config/llama3_8b.json");
                assert!(!model.fp8);
                assert_eq!(*tp_size, 4);
            }
            other => panic!("expected llama3_dense_tp, got {other:?}"),
        }
        assert!(matches!(
            g.worker,
            IterWorkerSel::WholePrompt { attn_gpu_memory_gb, .. } if attn_gpu_memory_gb == 80.0
        ));
        assert_eq!(cfg.io().log_level, LogLevel::Info);
        assert!(cfg.io().log_stage_transitions);
        assert_eq!(cfg.workload().request_rate, 10.0);
        assert_eq!(cfg.workload().arrival_mode, "trace_timed");
    }

    #[test]
    fn legacy_replay_mode_is_not_accepted() {
        let legacy = UNIFIED_YAML.replace("arrival_mode: trace_timed", "replay_mode: open_loop");
        let error = serde_yaml::from_str::<RunConfig>(&legacy).unwrap_err();
        assert!(error.to_string().contains("replay_mode"), "{error}");
    }

    /// The trace decides whether rounds chain; a config that still says
    /// is refused rather than half obeyed.
    #[test]
    fn session_dependency_is_not_a_workload_field() {
        let legacy = UNIFIED_YAML.replace(
            "arrival_mode: trace_timed",
            "arrival_mode: trace_timed, session_dependency: independent",
        );
        let error = serde_yaml::from_str::<RunConfig>(&legacy).unwrap_err();
        assert!(error.to_string().contains("session_dependency"), "{error}");
    }

    #[test]
    fn json_parses_same_as_yaml() {
        // YAML is a JSON superset; the equivalent JSON must parse identically.
        let json = serde_json::json!({
            "deployment": "unified",
            "workload": {"trace_files": ["t.csv"], "input_file_format": "text-generation-independent", "arrival_mode": "trace_timed", "duration_ms": 5000.0, "run_to_end": true, "request_rate": 10.0},
            "io": {"log_dir": "logs", "log_level": "info", "log_output_token_times": false},
            "pools": {"main": {"placement": "least-queued", "groups": [
                {"gpu": "H200", "replicas": 1,
                 "arch": {"type": "llama3_dense", "model_config": "m.json", "fp8": false},
                 "worker": {"type": "whole_prompt", "attn_gpu_memory_gb": 80.0}}
            ]}}
        });
        let cfg: RunConfig = serde_json::from_value(json).expect("parse unified json");
        let RunConfig::Unified(u) = &cfg else {
            panic!("expected unified");
        };
        assert!(matches!(
            u.pools.main.groups[0].arch,
            IterArchSel::Llama3Dense { .. }
        ));
    }

    #[test]
    fn backends_overrides_parse_and_default_empty() {
        // Absent `backends:` → empty map (serde default), i.e. no overrides.
        let cfg: RunConfig = serde_yaml::from_str(UNIFIED_YAML).unwrap();
        let RunConfig::Unified(u) = &cfg else {
            unreachable!()
        };
        assert!(u.backends.is_empty());

        // Present → `pool → role → candidate backends`, the shape the launcher
        // writes from a preset's `backends_file`. Keys are pool-prefix-stripped
        // dotted role names; values are the best-of-N candidate lists.
        let with = format!(
            "{UNIFIED_YAML}\nbackends:\n  \
             main:\n    \
             \"unified.attn.qkv\": [fa2, fa3]\n    \
             \"unified.mlp.down\": [torch]\n"
        );
        let cfg: RunConfig = serde_yaml::from_str(&with).expect("parse backends block");
        let RunConfig::Unified(u) = &cfg else {
            unreachable!()
        };
        assert_eq!(u.backends["main"]["unified.attn.qkv"], vec!["fa2", "fa3"]);
        assert_eq!(u.backends["main"]["unified.mlp.down"], vec!["torch"]);
    }

    fn io_with(extra: &str) -> anyhow::Result<CostLogPolicy> {
        let yaml = UNIFIED_YAML.replace(
            "log_output_token_times: false }",
            &format!("log_output_token_times: false{extra} }}"),
        );
        let cfg: RunConfig = serde_yaml::from_str(&yaml).expect("parse io");
        cfg.io().cost_log_policy()
    }

    #[test]
    fn cost_log_mode_defaults_to_full_and_validates_the_stride() {
        assert_eq!(io_with("").unwrap(), CostLogPolicy::Full);
        assert_eq!(io_with(", cost_log_mode: off").unwrap(), CostLogPolicy::Off);
        assert_eq!(
            io_with(", cost_log_mode: stride, cost_log_stride_iterations: 16").unwrap(),
            CostLogPolicy::Stride {
                iterations: NonZeroU32::new(16).unwrap()
            }
        );
        for bad in [
            ", cost_log_mode: stride",
            ", cost_log_mode: stride, cost_log_stride_iterations: 0",
            ", cost_log_mode: full, cost_log_stride_iterations: 8",
            ", cost_log_mode: off, cost_log_stride_iterations: 8",
        ] {
            assert!(io_with(bad).is_err(), "{bad} must be rejected");
        }
    }

    #[test]
    fn num_layers_omittable() {
        // num_layers absent → None (genuine optionality).
        let cfg: RunConfig = serde_yaml::from_str(UNIFIED_YAML).unwrap();
        let RunConfig::Unified(u) = &cfg else {
            unreachable!()
        };
        assert!(u.pools.main.groups[0].arch.model().num_layers.is_none());
    }

    #[test]
    fn bad_arch_tag_rejected() {
        let bad = UNIFIED_YAML.replace("llama3_dense_tp", "no_such_arch");
        assert!(serde_yaml::from_str::<RunConfig>(&bad).is_err());
    }

    #[test]
    fn a_group_with_zero_replicas_is_a_config_error() {
        let error =
            serde_yaml::from_str::<RunConfig>(&UNIFIED_YAML.replace("replicas: 1", "replicas: 0"))
                .unwrap_err()
                .to_string();
        assert!(error.contains("replicas must be at least 1"), "{error}");
    }

    #[test]
    fn unknown_group_field_rejected() {
        // deny_unknown_fields on GroupSpec (a plain struct) catches stray keys.
        let bad = UNIFIED_YAML.replace("replicas: 1", "replicas: 1\n        bogus: 3");
        assert!(serde_yaml::from_str::<RunConfig>(&bad).is_err());
    }

    #[test]
    fn pd_two_pools_parse() {
        let yaml = r#"
deployment: pd
workload: { trace_files: ["t.csv"], input_file_format: text-generation-independent, arrival_mode: trace_timed, duration_ms: 5000.0, run_to_end: false, request_rate: 10.0 }
io: { log_dir: "logs", log_level: info, log_output_token_times: false }
pools:
  prefill:
    placement: least-queued
    groups:
      - { gpu: "H200", replicas: 2, arch: {type: llama3_dense_tp, model_config: "m.json", fp8: false, tp_size: 8}, worker: {type: whole_prompt, attn_gpu_memory_gb: 80.0} }
  decode:
    placement: least-queued
    groups:
      - { gpu: "H200", replicas: 4, arch: {type: llama3_dense_tp, model_config: "m.json", fp8: false, tp_size: 2}, worker: {type: whole_prompt, attn_gpu_memory_gb: 80.0} }
"#;
        let cfg: RunConfig = serde_yaml::from_str(yaml).expect("parse pd");
        let RunConfig::Pd(p) = &cfg else {
            panic!("expected pd")
        };
        assert_eq!(p.pools.prefill.groups[0].replicas, 2);
        assert_eq!(p.pools.decode.groups[0].replicas, 4);
    }

    #[test]
    fn afd_two_pools_parse() {
        // AFD config: an attn pool (DP shards, qwen3_attn) + an ffn pool (one
        // aggregated replica, qwen3_ffn_moe). Mirrors `pd_two_pools_parse`.
        let yaml = r#"
deployment: afd
workload: { trace_files: ["t.csv"], input_file_format: text-generation-independent, arrival_mode: trace_timed, duration_ms: 5000.0, run_to_end: false, request_rate: 10.0 }
io: { log_dir: "logs", log_level: info, log_output_token_times: false }
pools:
  attn:
    placement: least-queued
    groups:
      - { gpu: "H200", replicas: 8, arch: {type: qwen3_attn_tp, model_config: "m.json", fp8: false, attn_tp_size: 4}, worker: {type: disagg_attn, attn_gpu_memory_gb: 80.0} }
  ffn:
    placement: least-queued
    groups:
      - { gpu: "H200", replicas: 1, arch: {type: qwen3_ffn_moe, routing: uniform, model_config: "m.json", fp8: false, attn_tp_size: 4, ep_size: 8, nvl_num_gpu: 8}, worker: {type: disagg_ffn} }
"#;
        let cfg: RunConfig = serde_yaml::from_str(yaml).expect("parse afd");
        let RunConfig::Afd(a) = &cfg else {
            panic!("expected afd")
        };
        assert_eq!(a.pools.attn.groups[0].replicas, 8);
        assert_eq!(a.pools.ffn.groups[0].replicas, 1);
        let AttnArchSel::Qwen3AttnTp(Qwen3AttnTp { attn_tp_size, .. }) = &a.pools.attn.groups[0].arch;
        assert_eq!(*attn_tp_size, 4);
        match &a.pools.ffn.groups[0].arch {
            FfnArchSel::Qwen3FfnMoe(Qwen3FfnMoe {
                attn_tp_size,
                ep_size,
                ..
            }) => {
                assert_eq!(*attn_tp_size, 4);
                assert_eq!(*ep_size, 8);
            }
            other => panic!("expected qwen3_ffn_moe, got {other:?}"),
        }
        assert!(matches!(
            a.pools.ffn.groups[0].worker,
            FfnWorkerSel::DisaggFfn { .. }
        ));
    }

    #[test]
    fn dp_attn_tp_ffn_parses() {
        // DP-attention arch carries two TP degrees.
        let yaml = r#"
deployment: unified
workload: { trace_files: ["t.csv"], input_file_format: text-generation-independent, arrival_mode: trace_timed, duration_ms: 5000.0, run_to_end: true, request_rate: 10.0 }
io: { log_dir: "logs", log_level: info, log_output_token_times: false }
pools:
  main:
    placement: least-queued
    groups:
      - gpu: "NVIDIA H200"
        replicas: 1
        arch: { type: llama3_dp_attn_tp_ffn, model_config: "m.json", fp8: false, attn_tp_size: 4, ffn_tp_size: 8 }
        worker: { type: whole_prompt, attn_gpu_memory_gb: 80.0 }
"#;
        let cfg: RunConfig = serde_yaml::from_str(yaml).expect("parse dp-attn unified");
        let RunConfig::Unified(u) = &cfg else {
            panic!("expected unified");
        };
        let g = &u.pools.main.groups[0];
        match &g.arch {
            IterArchSel::Llama3DpAttnTpFfn(Llama3DpAttnTpFfn {
                model,
                attn_tp_size,
                ffn_tp_size,
            }) => {
                assert_eq!(model.model_config, "m.json");
                assert_eq!(*attn_tp_size, 4);
                assert_eq!(*ffn_tp_size, 8);
            }
            other => panic!("expected llama3_dp_attn_tp_ffn, got {other:?}"),
        }
        assert!(matches!(
            g.worker,
            IterWorkerSel::WholePrompt { attn_gpu_memory_gb, .. } if attn_gpu_memory_gb == 80.0
        ));
    }

    #[test]
    fn a_network_block_parses_and_counts_the_domains_its_gpus_span() {
        let network: NetworkSpec = serde_yaml::from_str("{}").unwrap();
        assert_eq!(network.inter_fabric, common::Fabric::Infiniband);
        // Packed: a B200 domain holds eight GPUs.
        assert_eq!(network.domains("NVIDIA B200", 8).unwrap(), 1);
        assert_eq!(network.domains("NVIDIA B200", 12).unwrap(), 2);
        let explicit: NetworkSpec =
            serde_yaml::from_str("{inter_fabric: roce, nvl_domains: [0, 0, 1, 1]}").unwrap();
        assert_eq!(explicit.domains("NVIDIA B200", 4).unwrap(), 2);
        assert!(explicit.domains("NVIDIA B200", 5).is_err());
        assert!(serde_yaml::from_str::<NetworkSpec>("{nic_per_domain: 2}").is_err());
    }
}
