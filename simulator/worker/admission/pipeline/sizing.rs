//! How much one microbatch carries: its token budget, its decode cap and the
//! length of a prompt's chunk. Both planners size by it.
//!
//! Prefill takes as much pending work as the token budget allows by default
//! (vLLM). A `MicrobatchBudget` (`microbatch_budget.rs`) can size it instead:
//! an even split over the pipeline depth, a budget that follows the backlog,
//! and a per-request cap. Their round is the prefill the pipeline holds:
//! started prompts' unscheduled tokens, queued prompts' tokens (before any
//! prefix hit, whether or not KV admits them yet), and the prefill tokens of
//! microbatches formed and not yet exited. Counting the in-flight tokens keeps
//! an even size steady through a round: one `P`-token prompt into an empty
//! pipeline runs as `depth` slices of `P / depth`, not a shrinking
//! `P/depth, 3P/depth^2, ...` series.
//!
//! A hybrid recurrent model with prefix caching ends every non-final chunk on
//! a state-checkpoint boundary (vLLM's `_mamba_block_aligned_split`, which
//! does not change under PP), via the same rule as unified chunked prefill.

use crate::worker::admission::chunked_prefill_admission::ChunkEndAlignment;
use crate::worker::admission::microbatch_budget::{BudgetTally, MicrobatchBudget};
use crate::worker::kv::{KvCacheStore, ResolvedPrefillContext};
use crate::worker::shared::advance_scope::PartitionId;
use common::Time;

use super::PipelineLifecycle;

pub(crate) struct MicrobatchSizing {
    /// Each partition's token budget in every microbatch.
    pub(crate) max_batch_tokens: u32,
    /// How much prefill each microbatch takes.
    pub(crate) budget: MicrobatchBudget,
    /// Microbatches the pipeline holds, which an even split divides the round
    /// by.
    pub(crate) depth: u16,
    /// Cap each partition's decodes at `ceil(resident decodes / depth)`, so
    /// the running requests split across the microbatches the pipeline holds
    /// and each returns to the next round on its own. Off (vLLM), nothing
    /// balances them: requests that become ready together stay in one
    /// microbatch and the other stages idle.
    pub(crate) balance_decodes: bool,
    /// Where chunks may end, when the engine can only checkpoint recurrent
    /// state on block boundaries.
    pub(crate) chunk_end_alignment: Option<ChunkEndAlignment>,
    /// Per-minute share of full-cap budgets, kept when the budget varies.
    tally: Option<BudgetTally>,
}

impl MicrobatchSizing {
    /// Greedy sizing (vLLM) as worker `worker`'s; the fields change it.
    pub(crate) fn new(
        max_batch_tokens: u32,
        budget: MicrobatchBudget,
        depth: u16,
        worker: u16,
    ) -> Self {
        assert!(
            max_batch_tokens > 0,
            "pipelined prefill cap must be positive"
        );
        assert!(depth > 0, "pipeline depth must be positive");
        Self {
            max_batch_tokens,
            budget,
            depth,
            balance_decodes: false,
            chunk_end_alignment: None,
            tally: budget.varies().then(|| BudgetTally::new(worker)),
        }
    }

    /// Schedule every partition's ready decodes, one token each, out of its
    /// budget; returns what each partition has left for prefill.
    pub(super) fn schedule_decodes(
        &self,
        lifecycle: &mut PipelineLifecycle,
        kv_store: &KvCacheStore,
    ) -> Vec<u32> {
        (0..kv_store.num_partitions() as PartitionId)
            .map(|partition| {
                let mut room = self.max_batch_tokens as usize;
                if self.balance_decodes {
                    let mut resident = 0_usize;
                    for (_, _) in kv_store.decode_members(partition) {
                        resident += 1;
                    }
                    room = room.min(resident.div_ceil(usize::from(self.depth)));
                }
                let scheduled = lifecycle.schedule_ready_decodes(kv_store, partition, |_| {
                    let takes = room > 0;
                    room -= usize::from(takes);
                    takes
                });
                self.max_batch_tokens - scheduled
            })
            .collect()
    }

    /// Cut the `left` tokens of a partition's budget to what the budget rule
    /// gives prefill. `round`: the prefill the pipeline holds for it (module
    /// docs), read only by a rule that needs it; `has_late`: its queue has a
    /// late request.
    pub(super) fn prefill_budget(
        &mut self,
        left: u32,
        round: impl FnOnce() -> u64,
        has_late: bool,
        now: Time,
    ) -> u32 {
        if !self.budget.varies() {
            return left;
        }
        let round = if self.budget.reads_round() {
            round()
        } else {
            0
        };
        let rule = self
            .budget
            .rule_budget(round, self.depth, has_late, self.max_batch_tokens);
        if let Some(tally) = self.tally.as_mut() {
            tally.record(now, rule >= self.max_batch_tokens);
        }
        left.min(rule)
    }

    /// The next chunk of a prompt at `resolved` within `budget`; 0: none fits.
    pub(super) fn chunk_tokens(&self, resolved: ResolvedPrefillContext, budget: u32) -> u32 {
        self.budget.chunk_tokens(
            resolved,
            budget,
            self.chunk_end_alignment,
            self.max_batch_tokens,
        )
    }
}
