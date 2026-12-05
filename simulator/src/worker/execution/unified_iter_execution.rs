//! Whole-iteration input construction and model-cost evaluation.
//!
//! `UnifiedIterExecution` owns the model and `CostBuffers`. It renders directly
//! from borrowed KV membership views, preserving the former worker's allocation
//! shape instead of materializing intermediate request snapshots.

use std::sync::Arc;

use crate::arch::contract::{ArchGroupInput, IterwiseUnifiedModel, UnifiedArchInput};
use crate::common::{SharedRequests, Time};
use crate::worker::cost_buffers::CostBuffers;
use crate::worker::execution::{IterModelExecution, PipelineStageExecution};
use crate::worker::kv::{IterWorkerKv, PrefixKv};
use crate::worker::types::IterBatchPlan;

pub struct UnifiedIterExecution<M: IterwiseUnifiedModel> {
    model: Arc<M>,
    cost: CostBuffers,
    observed_chunks: std::cell::RefCell<Vec<(u32, u32)>>,
    observations: Option<std::io::BufWriter<std::fs::File>>,
}

impl<M: IterwiseUnifiedModel> UnifiedIterExecution<M> {
    pub(crate) fn new(model: Arc<M>, cost: CostBuffers) -> Self {
        Self { model, cost, observed_chunks: Default::default(), observations: std::env::var_os("M4_CHUNK_OBSERVATIONS")
            .map(|path| std::io::BufWriter::new(std::fs::File::create(path).expect("chunk log"))) }
    }

    fn build_input<K: IterWorkerKv + PrefixKv>(
        &self,
        kv_store: &K,
        _requests: &SharedRequests,
        batch_plan: &IterBatchPlan,
        out: &mut UnifiedArchInput,
    ) {
        let num_partitions = kv_store.num_partitions();
        self.observed_chunks.borrow_mut().clear();
        out.cp_prefix_broadcast_tokens.clear();
        let broadcast = self.model.broadcasts_prefill_prefix();
        out.groups
            .resize_with(num_partitions, ArchGroupInput::default);
        out.groups.truncate(num_partitions);

        for partition in 0..num_partitions as u16 {
            let group = &mut out.groups[partition as usize];
            group.clear();
            kv_store.visit_prefill_admits(partition, |request| {
                let resolved_prefill = kv_store.resolved_prefill_context(request);
                let (prefix_tokens, chunk_tokens) = resolved_prefill.active_chunk();
                if self.observations.is_some() { self.observed_chunks.borrow_mut().push((request.0,chunk_tokens)); }
                if broadcast
                    && prefix_tokens > 0
                    && prefix_tokens == resolved_prefill.resident_prefix_tokens()
                {
                    out.cp_prefix_broadcast_tokens.push(prefix_tokens);
                }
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
    }

    pub(crate) fn evaluate_iteration(
        &mut self,
        input: &UnifiedArchInput,
        iteration: u64,
        now: Time,
    ) -> Time {
        let elapsed = self.cost.run_iter(self.model.as_ref(), input, iteration, now);
        if let Some(out) = &mut self.observations {
            use std::io::Write;
            for &(request, rows) in self.observed_chunks.get_mut().iter() {
                writeln!(out, "{iteration},{request},{rows}").expect("record chunk");
            }
        }
        elapsed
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
