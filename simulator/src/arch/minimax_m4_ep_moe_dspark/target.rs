//! The M4 target alone (`draft_tokens = 0`) behind the ordinary iter-wise
//! interface: the chunked-prefill worker's face of the TP/DP archs, and the
//! stage graph [`super::pp`] runs. One decode row per request.

use super::*;
use crate::arch::contract::{
    IterwiseUnifiedModel, SpeculativeArchGroupInput, SpeculativeDecodeInput, UnifiedArchInput,
};

pub struct MinimaxM4TargetModel(pub MinimaxM4Model);

impl MinimaxM4TargetModel {
    pub(super) fn step(&self, batch: &UnifiedArchInput) -> std::result::Result<MultiStep, String> {
        if self.0.parallel.draft_tokens != 0 {
            return Err("the target-only face runs a model built with draft_tokens 0".into());
        }
        let groups = batch
            .groups
            .iter()
            .map(|g| SpeculativeArchGroupInput {
                batch_tokens: g.batch_tokens,
                prefill_tokens: g.prefill_tokens,
                decode_tokens: g.decode_tokens,
                prefill_chunk_pairs: g.prefill_chunk_pairs.clone(),
                decode_requests: g
                    .decode_kv_lens
                    .iter()
                    .map(|&kv_len| SpeculativeDecodeInput {
                        kv_len,
                        query_len: 1,
                        committed_rows: 1,
                    })
                    .collect(),
                total_kv_len: g.total_kv_len,
            })
            .collect();
        self.0.normalize(&SpeculativeArchInput {
            draft_tokens: 0,
            groups,
            tokens_per_source_rank: batch.tokens_per_source_rank.clone(),
            dsa_cp: Vec::new(),
        })
    }
}

impl IterwiseUnifiedModel for MinimaxM4TargetModel {
    fn check_input(&self, batch: &UnifiedArchInput) -> std::result::Result<(), String> {
        self.step(batch).map(|_| ())
    }

    fn eval_iter(
        &self,
        batch: &UnifiedArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
    ) -> LeafMetrics {
        let step = self.step(batch).expect("invalid MiniMax-M4 target input");
        self.0.eval_checked(&step, slots, scratch, None)
    }

    fn eval_iter_with_inputs(
        &self,
        batch: &UnifiedArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>,
    ) -> LeafMetrics {
        inputs.clear();
        let step = self.step(batch).expect("invalid MiniMax-M4 target input");
        self.0.eval_checked(&step, slots, scratch, Some(inputs))
    }

    /// MSA2's forced current page and completed index groups make the
    /// necessary work non-linear in the KV total, so `model.work` needs each
    /// decode request's length.
    fn logs_decode_kv_lens(&self) -> bool {
        true
    }

    fn cost_log_manifest(&self) -> CostManifest {
        self.0.cost_tree().manifest()
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.0.kv_cache_layout.clone()
    }

    fn weight_layout(&self) -> Option<WeightLayout> {
        Some(self.0.weights.clone())
    }

    fn kv_host_offload(&self) -> Option<crate::arch::contract::KvHostOffload> {
        self.0.kv_host_offload()
    }

    fn gpus_per_replica(&self) -> u16 {
        self.0.parallel.ep_size()
    }

    fn num_attn_dp_groups(&self) -> u16 {
        self.0.parallel.attn_dp_groups()
    }

    fn num_attn_shards(&self) -> u16 {
        self.0.parallel.attn_shards()
    }
}
