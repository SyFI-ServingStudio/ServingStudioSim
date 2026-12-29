//! Build a [`LocalWorker`] from the same config as the worker it replaces.
//! Choices are read here once; nothing asks again while the worker runs.

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::ensure;
use common::{PoolId, SharedRequests, WorkerId};
use contract::{IterwiseUnifiedModel, PrefixRedistribution};
use ledger::{Ledger, Order, Reserve, Score};

use crate::worker::admission::{MicrobatchBudget, PendingOrderKind, StartedOrder};
use crate::worker::cache;
use crate::worker::config::{BatchPolicy, DecodeRetractionPolicy, DpPlacement, KvAdmissionConfig};
use crate::worker::gpu_cluster::SharedGpuCluster;
use crate::worker::kv::{PrefixCachePolicy, StateRetention};
use crate::worker::schedule::{
    fewest_outputs, mixed, newest, prefill_first, BoundedFuture, Budget, ConversationStart, Fifo,
    LongestPrefix, QueueTime, Rules, Schedule, ShortestPrefill, Victim, WholeOutput,
};
use crate::worker::types::WorkerConfig;
use crate::worker::workers::iter_build_essentials::{
    prefill_chunk_end_quantum, prepare_iter_build_essentials, resolve_kv_accounting,
};

use super::local_worker::LocalWorker;
use super::place::Place;

/// The choices that can be exchanged alone. The row budget is not one: the KV
/// charge of a sliding window depends on it, so it comes from the config.
pub struct Policy {
    pub schedule: Schedule,
    pub order: Box<dyn Order>,
    pub rules: Rules,
    pub reserve: Box<dyn Reserve>,
    pub place: Place,
    pub evict_first: Score,
}

impl Policy {
    /// The policy `config` names for a worker of `ranks` ranks.
    fn of(config: &WorkerConfig, ranks: usize, cut_every: Option<u32>) -> anyhow::Result<Self> {
        let (reserve, victim): (Box<dyn Reserve>, Victim) = match config.kv_admission {
            KvAdmissionConfig::FullFootprint => (Box::new(WholeOutput), newest),
            KvAdmissionConfig::BoundedFuture(bounded) => {
                ensure!(bounded.page_size == 1, "KV pages are one token");
                (
                    Box::new(BoundedFuture::new(
                        ranks,
                        bounded.max_future_tokens,
                        bounded.initial_new_token_ratio,
                        bounded.minimum_new_token_ratio,
                        bounded.new_token_ratio_decay_steps,
                        bounded.retract_decode_steps,
                    )),
                    match bounded.retraction_policy {
                        DecodeRetractionPolicy::Length => fewest_outputs,
                        DecodeRetractionPolicy::Fcfs => newest,
                    },
                )
            }
        };
        let requeues_last = matches!(
            config.kv_admission,
            KvAdmissionConfig::BoundedFuture(b) if b.retraction_policy == DecodeRetractionPolicy::Length
        );
        let order: Box<dyn Order> = match config.pending_order {
            PendingOrderKind::Fifo if requeues_last => Box::new(QueueTime),
            PendingOrderKind::Fifo => Box::new(Fifo),
            PendingOrderKind::SessionStart => Box::new(ConversationStart),
            PendingOrderKind::ShortestPrefillFirst => Box::new(ShortestPrefill),
            PendingOrderKind::LongestPrefixMatch => Box::new(LongestPrefix),
            PendingOrderKind::ShortestJobFirst => {
                anyhow::bail!("shortest-job-first needs output lengths an engine does not know")
            }
        };
        Ok(Self {
            schedule: match config.batch_policy {
                BatchPolicy::Mix => mixed,
                BatchPolicy::SeparatePrefillPriority => prefill_first,
            },
            order,
            rules: Rules {
                budget: Budget { cut_every },
                victim,
            },
            reserve,
            place: match config.dp_placement {
                DpPlacement::RoundRobin => Place::RoundRobin { next: 0 },
                DpPlacement::VllmLeastLoaded => Place::LeastLoaded { next: 0 },
                DpPlacement::LateBinding => anyhow::bail!("late binding is not supported yet"),
            },
            evict_first: match config.prefix_cache {
                crate::worker::kv::PrefixCacheConfig::Opportunistic { policy, .. } => {
                    match policy {
                        PrefixCachePolicy::Lru => cache::least_recent,
                        PrefixCachePolicy::Fifo => cache::first_in,
                        PrefixCachePolicy::Lfu => cache::least_used,
                        PrefixCachePolicy::LargestFirst => cache::largest,
                    }
                }
                crate::worker::kv::PrefixCacheConfig::Disabled => cache::least_recent,
            },
        })
    }
}

/// Fail on an option this worker would otherwise ignore. Every field of the
/// config is named, so a new one does not compile until it is decided here.
fn refuse_unsupported(config: &WorkerConfig) -> anyhow::Result<()> {
    let WorkerConfig {
        // Read by `build_local_worker`, `Policy::of` or what they call.
        attn_kv_bytes: _,
        log_output_token_times: _,
        log_stage_transitions: _,
        kv_log_stride: _,
        cost_log: _,
        gpu_time_multiplier: _,
        prefill_gpu_time_multiplier: _,
        max_batch_tokens: _,
        pending_order: _,
        batch_policy: _,
        kv_admission: _,
        prefix_cache: _,
        kv_overhead: _,
        prefix_resume_points: _,
        prefix_resume_interval: _,
        kv_part_padding: _,
        kv_block_tokens: _,
        kv_max_in_flight_tokens: _,
        max_model_len: _,
        prefill_chunk_alignment: _,
        dp_placement: _,
        // The chunked recipe derives it from `dp_placement` and the ranks.
        balance: _,
        // These only shape a feature refused below.
        recurrent_state_anchors_in_place: _,
        pd_writeback_payload: _,
        pd_handoff_queue: _,
        prefix_tier_balanced_load: _,
        prefix_tier_unique_bytes: _,
        prefix_tier_read_wait: _,
        prefix_tier_warm_start: _,
        prefix_tier_loading_area: _,
        tier_state_compression_ratio: _,
        prefix_tier_keep_prefix_copies: _,
        speculative_acceptance_seed: _,
        balance_decode_microbatches,
        balanced_retention,
        microbatch_budget,
        started_order,
        force_schedule,
        back_batching,
        pipeline_extra_in_flight,
        pipeline_split_back,
        prefill_rank,
        state_retention,
        external_decode,
        pd_handoff,
        pd_writeback,
        pd_decode_rank_cap,
        pd_early_handoff,
        prefix_tiers,
        speculative_draft_tokens,
        dp_even_rank_split,
        cross_prefix_affinity_slack,
        dsa_cp,
    } = config;
    let unsupported = [
        ("balanced decode microbatches", *balance_decode_microbatches),
        ("balanced retention", balanced_retention.is_some()),
        (
            "a backlog-sized budget",
            *microbatch_budget != MicrobatchBudget::default(),
        ),
        (
            "shortest-remaining started prompts",
            *started_order != StartedOrder::StartOrder,
        ),
        ("a forced schedule", force_schedule.is_some()),
        ("back batching", back_batching.is_some()),
        (
            "a pipeline",
            *pipeline_extra_in_flight > 0 || *pipeline_split_back,
        ),
        ("ranked prefill", prefill_rank.is_some()),
        (
            "more than one retained state",
            *state_retention != StateRetention::Latest { k: 1 },
        ),
        ("external decode", *external_decode),
        (
            "PD",
            pd_handoff.is_some()
                || *pd_writeback
                || pd_decode_rank_cap.is_some()
                || *pd_early_handoff,
        ),
        ("host tiers", !prefix_tiers.is_empty()),
        ("speculation", *speculative_draft_tokens > 0),
        ("an even rank split", *dp_even_rank_split),
        (
            "cross-stream prefixes",
            cross_prefix_affinity_slack.is_some(),
        ),
        ("DSA parallel prefill", dsa_cp.is_some()),
    ];
    for (feature, asked) in unsupported {
        ensure!(!asked, "the ledger worker does not support {feature} yet");
    }
    Ok(())
}

/// `change` edits the policy the config names, for a policy no config names.
#[allow(clippy::too_many_arguments)]
pub fn build_local_worker<M: IterwiseUnifiedModel>(
    id: WorkerId,
    pool_tag: &'static str,
    model: Arc<M>,
    requests: SharedRequests,
    config: WorkerConfig,
    cost_log_dir: Option<PathBuf>,
    pool: PoolId,
    gpu_name: &str,
    cluster: SharedGpuCluster,
    change: impl FnOnce(&mut Policy),
) -> anyhow::Result<LocalWorker<M>> {
    refuse_unsupported(&config)?;
    ensure!(
        model.kv_host_offload().is_none()
            && model.prefix_redistribution() != PrefixRedistribution::WholePrefix,
        "the ledger worker keeps each context whole in its rank's GPU memory"
    );
    let rows_per_rank = config.max_batch_tokens.unwrap_or(0);
    ensure!(
        rows_per_rank > 0,
        "the ledger worker needs a positive max_batch_tokens"
    );
    let ranks = usize::from(model.num_attn_dp_groups().max(1));
    let shards = model.num_attn_shards();
    let accounting = resolve_kv_accounting(&model.kv_cache_layout(), shards, &config);
    let mut policy = Policy::of(
        &config,
        ranks,
        prefill_chunk_end_quantum(&accounting, &config),
    )?;
    change(&mut policy);
    let essentials = prepare_iter_build_essentials(
        id,
        pool_tag,
        requests,
        &config,
        cost_log_dir,
        pool,
        gpu_name,
        &cluster,
        model.gpus_per_replica(),
        model.cost_log_manifest(),
        &accounting,
        ranks,
    );
    let retained = config.prefix_cache.resolve_units(&accounting, shards);
    Ok(LocalWorker {
        context: essentials.context,
        cost: essentials.cost,
        model,
        ledger: Ledger::new(
            ranks,
            rows_per_rank,
            accounting,
            policy.order,
            retained.max_retained_units,
            policy.evict_first,
        ),
        schedule: policy.schedule,
        rules: policy.rules,
        reserve: policy.reserve,
        place: policy.place,
        inbox: Vec::new(),
        computing: None,
        steps: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_option_it_would_ignore_is_refused() {
        assert!(refuse_unsupported(&WorkerConfig::default()).is_ok());
        let speculating = WorkerConfig {
            speculative_draft_tokens: 3,
            ..WorkerConfig::default()
        };
        let error = refuse_unsupported(&speculating).unwrap_err().to_string();
        assert!(error.contains("speculation"), "{error}");
    }
}
