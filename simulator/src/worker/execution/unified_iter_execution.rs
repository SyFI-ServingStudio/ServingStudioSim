//! Whole-iteration input construction and model-cost evaluation.
//!
//! `UnifiedIterExecution` owns the model and `CostBuffers`. It renders directly
//! from borrowed KV membership views, preserving the former worker's allocation
//! shape instead of materializing intermediate request snapshots.

use std::sync::Arc;

use crate::arch::contract::{ArchGroupInput, DsaCpScope, IterwiseUnifiedModel, UnifiedArchInput};
use crate::common::{SharedRequests, Time};
use crate::worker::cost_buffers::CostBuffers;
use crate::worker::execution::{IterModelExecution, PipelineStageExecution};
use crate::worker::kv::{IterWorkerKv, PrefixKv};
use crate::worker::types::IterBatchPlan;

use super::dsa_cp_split::{lower_dsa_cp, RankDsaWork};
use crate::worker::admission::DsaCpSplit;

pub struct UnifiedIterExecution<M: IterwiseUnifiedModel> {
    model: Arc<M>,
    cost: CostBuffers,
    /// How a DSA context-parallel chunk splits over the ranks; `None` when
    /// the worker runs none.
    dsa_cp_split: Option<DsaCpSplit>,
    /// What of such a chunk runs on the segments' ranks.
    dsa_cp_scope: DsaCpScope,
}

impl<M: IterwiseUnifiedModel> UnifiedIterExecution<M> {
    pub(crate) fn new(model: Arc<M>, cost: CostBuffers) -> Self {
        Self {
            model,
            cost,
            dsa_cp_split: None,
            dsa_cp_scope: DsaCpScope::Dsa,
        }
    }

    /// Split the plan's DSA context-parallel chunks with `split` and run
    /// `scope` of each on its segments' ranks; the model must run DSA context
    /// parallel, and price `scope`.
    pub(crate) fn with_dsa_cp_split(mut self, split: DsaCpSplit, scope: DsaCpScope) -> Self {
        let facts = self
            .model
            .dsa_context_parallel()
            .expect("DSA context parallel needs an arch compiled with dsa_context_parallel");
        assert!(
            scope != DsaCpScope::Layer || facts.layer_scope,
            "dsa_cp_scope: layer needs an arch compiled with layer_context_parallel: true"
        );
        self.dsa_cp_split = Some(split);
        self.dsa_cp_scope = scope;
        self
    }

    fn build_input<K: IterWorkerKv + PrefixKv>(
        &self,
        kv_store: &K,
        _requests: &SharedRequests,
        batch_plan: &IterBatchPlan,
        out: &mut UnifiedArchInput,
    ) {
        let num_partitions = kv_store.num_partitions();
        out.groups
            .resize_with(num_partitions, ArchGroupInput::default);
        out.groups.truncate(num_partitions);

        for partition in 0..num_partitions as u16 {
            let group = &mut out.groups[partition as usize];
            group.clear();
            kv_store.visit_prefill_admits(partition, |request| {
                let resolved_prefill = kv_store.resolved_prefill_context(request);
                let (prefix_tokens, chunk_tokens) = resolved_prefill.active_chunk();
                group
                    .prefill_chunk_pairs
                    .push((prefix_tokens, chunk_tokens));
                group.prefill_tokens += chunk_tokens;
            });
            if batch_plan.partition_runs_decode(partition) {
                kv_store.visit_decode_members(partition, |request, current_kv| {
                    if batch_plan.decode_member_runs(partition, request) {
                        group.decode_kv_lens.push(current_kv as u32);
                        group.total_kv_len += current_kv as u32;
                    }
                });
            }
            group.decode_tokens = group.decode_kv_lens.len() as u32;
            group.batch_tokens = group.prefill_tokens + group.decode_tokens;
        }
        out.back_pass.clone_from(&batch_plan.back_pass);
        if num_partitions > 1 {
            out.tokens_per_source_rank.clear();
            out.tokens_per_source_rank
                .extend(out.groups.iter().map(|group| group.batch_tokens));
        } else {
            out.tokens_per_source_rank.clear();
        }
        out.dsa_cp.clear();
        if !batch_plan.dsa_cp.is_empty() {
            let split = self
                .dsa_cp_split
                .expect("a DSA context-parallel plan needs with_dsa_cp_split");
            let ranks: Vec<RankDsaWork<'_>> = out
                .groups
                .iter()
                .map(|group| RankDsaWork {
                    prefill_chunk_pairs: &group.prefill_chunk_pairs,
                    decode_kv_lens: group.decode_kv_lens.clone(),
                    rows: group.batch_tokens,
                })
                .collect();
            let mut chunks = Vec::new();
            lower_dsa_cp(
                kv_store,
                batch_plan,
                split,
                self.dsa_cp_scope,
                &ranks,
                |pairs, segments, decodes| self.model.dsa_rank_time_ms(pairs, segments, decodes),
                if self.dsa_cp_scope == DsaCpScope::Layer {
                    self.model.dsa_cp_row_ms_per_token()
                } else {
                    0.0
                },
                &mut chunks,
            );
            drop(ranks);
            out.dsa_cp = chunks;
        }
    }

    pub(crate) fn evaluate_iteration(
        &mut self,
        input: &UnifiedArchInput,
        iteration: u64,
        now: Time,
    ) -> Time {
        self.cost
            .run_iter(self.model.as_ref(), input, iteration, now)
    }
}

impl<M, K> IterModelExecution<K> for UnifiedIterExecution<M>
where
    M: IterwiseUnifiedModel,
    K: IterWorkerKv + PrefixKv,
{
    type Input = UnifiedArchInput;

    fn build_iteration_input(
        &self,
        kv_store: &K,
        requests: &SharedRequests,
        batch_plan: &IterBatchPlan,
        out: &mut Self::Input,
    ) {
        self.build_input(kv_store, requests, batch_plan, out);
    }

    fn evaluate_iteration(&mut self, input: &Self::Input, iteration: u64, now: Time) -> Time {
        UnifiedIterExecution::evaluate_iteration(self, input, iteration, now)
    }
}

impl<M: IterwiseUnifiedModel> PipelineStageExecution for UnifiedIterExecution<M> {
    fn evaluate_stage(&mut self, input: &UnifiedArchInput, microbatch: u64, start: Time) -> Time {
        UnifiedIterExecution::evaluate_iteration(self, input, microbatch, start)
    }

    fn stage_send_bytes(&self, input: &UnifiedArchInput) -> Option<u64> {
        self.model.pipeline_send_bytes(input)
    }
}
