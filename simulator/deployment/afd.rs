//! `afd` deployment — attention-FFN disaggregation. Two pools: a data-parallel
//! pool of [`SlotAttentionWorker`](crate::worker::SlotAttentionWorker)s (one DP shard
//! each) and a single aggregated [`BufferedFfnWorker`](crate::worker::BufferedFfnWorker)
//! replica, wired into an [`AfdFlow`]. The attn pool's controller aggregates every
//! shard's same-slot output into one big ffn batch (the defining AFD mechanism)
//! and holds the per-layer flush barrier that keeps the shards in lockstep.
//!
//! The attn↔ffn QKV transfer cost reuses the profiled `p2p_inter` curve (same as
//! PD's KV handoff); `build_transfer_cost` wires it, keyed on the ffn (aggregation
//! receiver) GPU. v1 uses one curve for both directions — a faithful per-direction
//! split is a later calibration item. Wired pairings are `qwen3_attn` →
//! `qwen3_ffn_moe` for BF16 and `qwen3_attn` → `qwen3_fp8_ffn_moe` for FP8;
//! both sides must agree on `ModelSpec.fp8`. Their `attn_tp_size` may differ
//! (they shard different work and the
//! handoff is TP-agnostic — see the `assemble` note); other pairings bail until an
//! experiment needs them.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use anyhow::{ensure, Context};

use crate::arch_selector::config::FfnArchSel;
use common::{Fabric, SharedRequests};
use crate::deployment::config::{AfdConfig, IoSpec};
use crate::orchestrator::config::{GroupSpec, PlacementPolicy, PoolSpec};
use crate::orchestrator::{
    AfdAttnPoolController, AfdFfnPoolController, AfdFlow, Flow, AFD_ATTN_POOL, AFD_FFN_POOL,
};
use kernel::kernels::{P2pInterKernel, P2pInterKernelConfig};
use kernel::PerfApiBridge;
use crate::arch_selector::programs;
use crate::worker::{
    resolve_prefix_cache_config, AttnWorkerSel, CostSource, FfnWorkerSel, GpuCluster,
    SharedGpuCluster, WorkerConfig,
};

use super::Deployment;

pub struct AfdDeployment;

/// Both pools' models share this dotted-leaf prefix (e.g. `afd.embedding`).
const MODEL_NAME: &str = "afd";

impl Deployment for AfdDeployment {
    const NAME: &'static str = "afd";
    type Config = AfdConfig;

    fn build(
        cfg: &AfdConfig,
        bridge: &PerfApiBridge,
        store: SharedRequests,
    ) -> anyhow::Result<Box<dyn Flow>> {
        let ag = single_group(&cfg.pools.attn, "attn")?;
        let fg = single_group(&cfg.pools.ffn, "ffn")?;

        ensure!(
            cfg.pools.attn.placement == PlacementPolicy::LeastQueued
                && cfg.pools.ffn.placement == PlacementPolicy::LeastQueued,
            "afd: placement applies to neither pool: a request goes to the attention worker \
             with the least projected KV, and FFN tasks rotate over the FFN workers"
        );

        // Several ffn replicas share the attn controller's per-layer tasks, each
        // replica a full EP-`ep_size` group. The rotation ignores slots, so a
        // slot's next layer can land on another replica than the one that would
        // pull it while computing: the overlap is optimistic there.
        //
        // Attn and ffn must share the same model_config — the QKV they exchange is
        // one logical tensor split across the attn/ffn boundary.
        ensure!(
            ag.arch.model().model_config == fg.arch.model().model_config,
            "afd: attn and ffn pools must share a model_config (attn={:?}, ffn={:?})",
            ag.arch.model().model_config,
            fg.arch.model().model_config,
        );

        let AttnWorkerSel::DisaggAttn {
            attn_gpu_memory_gb,
            kv_accounting,
            gpu_time_multiplier: attn_time_multiplier,
            prefix_cache_mode,
            prefix_cache_policy,
            prefix_cache_max_gpu_memory_gb,
        } = &ag.worker;
        let FfnWorkerSel::DisaggFfn {
            gpu_time_multiplier: ffn_time_multiplier,
        } = &fg.worker;
        let mut attn_wc = WorkerConfig {
            attn_kv_bytes: (attn_gpu_memory_gb * 1e9) as u64,
            prefix_cache: resolve_prefix_cache_config(
                "afd attention",
                *prefix_cache_mode,
                *prefix_cache_policy,
                *prefix_cache_max_gpu_memory_gb,
                *attn_gpu_memory_gb,
            )?,
            max_model_len: ag.arch.max_model_len().ok(),
            ..worker_config(&cfg.io, *attn_time_multiplier)?
        };
        kv_accounting.apply("afd attention", &mut attn_wc)?;
        // The ffn workers hold no KV.
        let ffn_wc = worker_config(&cfg.io, *ffn_time_multiplier)?;

        // attn↔ffn transfer cost: profiled p2p curve, keyed on the ffn GPU (the
        // aggregation receiver). Built once here (the bridge lives at L7).
        let cost = build_transfer_cost(&fg.gpu, bridge)?;

        // Only this arch pairing is wired (others bail below). The attn and ffn
        // `attn_tp_size` are INDEPENDENT — they shard different work (attn: the
        // attention core; ffn: the qkv / o_proj projections), and the cross-pool
        // handoff that connects them is TP-agnostic: `ffn_to_attn_bytes_per_token` /
        // `attn_to_ffn_bytes_per_token` are full un-sharded wire sizes (model dims
        // only, not `attn_tp`), and `GpuCluster::submit_transfer` already prices a
        // send/recv group of differing link counts (`bytes / side_count` per leg,
        // slower side bounds). So a tp=2 ffn projecting QKV and scattering to a tp=4
        // attn pool is a valid, costable topology — each pool models its own
        // sharding. `attn_replicas` (physical attn shard count) is likewise free.
        //
        // Each pool's build is scoped by a single per-pool call: it activates that
        // pool's backend overrides (run) and tags it for the enumerate walk (emit),
        // and the guard restores both on drop — so ffn kernels never inherit attn's
        // overrides. `build_transfer_cost` above ran with no active pool/override —
        // the AFD QKV comm kernel is deployment-level, not part of either pool.
        let (attn_spec, ffn_spec) = (ag.arch.model(), fg.arch.model());
        let (provider, ffn_fp8) = match &fg.arch {
            FfnArchSel::Qwen3FfnMoe { .. } => ("qwen3_ffn_moe is the BF16 provider", false),
            FfnArchSel::Qwen3Fp8FfnMoe { .. } => ("qwen3_fp8_ffn_moe is the FP8 provider", true),
        };
        ensure!(
            attn_spec.fp8 == ffn_fp8 && ffn_spec.fp8 == ffn_fp8,
            "afd: {provider}, so both paired models must set fp8={ffn_fp8} (attn={}, ffn={})",
            attn_spec.fp8,
            ffn_spec.fp8,
        );
        let attn_model = {
            let _scope = bridge.with_backend_overrides("attn", cfg.backends.get("attn"));
            Arc::new(programs::attention_side(&ag.arch, &ag.gpu, MODEL_NAME, bridge)?)
        };
        let ffn_model = {
            let _scope = bridge.with_backend_overrides("ffn", cfg.backends.get("ffn"));
            Arc::new(programs::ffn_side(&fg.arch, &fg.gpu, MODEL_NAME, bridge)?)
        };
        // The slots are independent micro-batches addressed by index, not tied to
        // layers, so one layer is enough.
        ensure!(
            contract::AttnLayerwiseModel::num_layers(&*attn_model) >= 1,
            "afd: model must have ≥1 layer"
        );
        Ok(assemble_afd_flow(
            attn_model,
            ffn_model,
            store,
            attn_wc,
            ffn_wc,
            ag.gpu.clone(),
            fg.gpu.clone(),
            ag.replicas,
            fg.replicas,
            cost,
            // Per-building-block cost_log goes under the run's log_dir, same
            // as a colocated run (the workers tag rows `attn` / `ffn`).
            Some(cfg.io.log_dir.clone()),
        ))
    }
}

// ── per-pool helpers ───────────────────────────────────────────────────────────

fn single_group<'a, A, W>(
    pool: &'a PoolSpec<A, W>,
    role: &str,
) -> anyhow::Result<&'a GroupSpec<A, W>> {
    ensure!(
        pool.groups.len() == 1,
        "afd: {role} pool supports a single homogeneous group (got {})",
        pool.groups.len()
    );
    Ok(&pool.groups[0])
}

/// What both pools' workers share.
fn worker_config(io: &IoSpec, gpu_time_multiplier: f64) -> anyhow::Result<WorkerConfig> {
    Ok(WorkerConfig {
        log_output_token_times: io.log_output_token_times,
        log_stage_transitions: io.log_stage_transitions,
        kv_log_stride: io.kv_log_stride,
        cost_log: io.cost_log_policy()?,
        gpu_time_multiplier,
        ..WorkerConfig::default()
    })
}

/// Assemble an [`AfdFlow`] from the two built models. Creates the shared cluster,
/// builds the attn pool then the ffn pool into it (so GPU ids continue across
/// pools), and wires the flow. The returned `Box<dyn Flow>` is the only `dyn`
/// erasure point.
#[allow(clippy::too_many_arguments)]
fn assemble_afd_flow<MA, MF>(
    attn_model: Arc<MA>,
    ffn_model: Arc<MF>,
    store: SharedRequests,
    attn_wc: WorkerConfig,
    ffn_wc: WorkerConfig,
    attn_gpu_name: String,
    ffn_gpu_name: String,
    attn_replicas: u16,
    ffn_replicas: u16,
    cost: CostSource,
    cost_log_dir: Option<std::path::PathBuf>,
) -> Box<dyn Flow>
where
    MA: contract::AttnLayerwiseModel,
    MF: contract::FfnLayerwiseModel,
{
    let cluster: SharedGpuCluster = Rc::new(RefCell::new(GpuCluster::new(cost)));
    // Kept for the post-registration `attach_logger` — `cost_log_dir` is moved
    // into the ffn pool below.
    let net_log_dir = cost_log_dir.clone();
    let attn = AfdAttnPoolController::new(
        attn_replicas,
        attn_model,
        Rc::clone(&store),
        attn_wc,
        AFD_ATTN_POOL,
        &attn_gpu_name,
        &cluster,
        cost_log_dir.clone(),
    );
    let ffn = AfdFfnPoolController::new(
        ffn_replicas,
        ffn_model,
        Rc::clone(&store),
        ffn_wc,
        AFD_FFN_POOL,
        &ffn_gpu_name,
        &cluster,
        cost_log_dir,
    );
    // Both pools have now self-registered their comm groups (with owner identity);
    // attach the `gpu_cluster` log so every attn↔ffn transfer is recorded. Runs
    // without a log dir leave the cluster logger-less.
    if let Some(dir) = net_log_dir.as_deref() {
        cluster.borrow_mut().attach_logger(dir);
    }
    Box::new(AfdFlow::new(store, attn, ffn, cluster))
}

/// Build the AFD attn↔ffn transfer cost source: the profiled `p2p_inter` curve for
/// the receiver GPU (same kernel PD uses for its KV handoff). v1 assumes a
/// cross-node (Infiniband) transfer; the curve is size-keyed (comm is modeled by
/// message bytes, not dtype), so an fp8 handoff is just fewer bytes on the same
/// curve — the fp8-width byte count is supplied by the arch's handoff size. Lists
/// nccl + nvshmem for parity with the collective ops (best-of-N picks the faster);
/// note p2p_inter is an analytical, backend-agnostic curve, so both resolve alike.
fn build_transfer_cost(gpu_name: &str, bridge: &PerfApiBridge) -> anyhow::Result<CostSource> {
    let kernel = P2pInterKernel::build(
        "afd_qkv_transfer".to_string(),
        P2pInterKernelConfig {
            backends: vec!["nccl", "nvshmem"],
            gpu_name: gpu_name.to_string(),
            fabric: Fabric::Infiniband,
        },
        bridge,
    )
    .with_context(|| format!("building p2p_inter kernel for AFD QKV transfer on {gpu_name}"))?;
    Ok(CostSource::Kernel(kernel))
}
