use super::*;
use crate::arch::contract::{
    IterwiseUnifiedModel, SpeculativeArchGroupInput, SpeculativeDecodeInput, UnifiedArchInput,
};

/// Target-only interface used by the PD worker recipes. The owner decode
/// side uses the same one-row target path as an M4 run with draft_tokens=0.
pub struct MinimaxM4TargetModel(pub MinimaxM4Model);

impl MinimaxM4TargetModel {
    pub(super) fn step(&self, batch: &UnifiedArchInput) -> std::result::Result<MultiStep, String> {
        if self.0.parallel.attention_layout == AttentionLayout::ContextParallel {
            return self.cp_step(batch);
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
            groups,
            ..Default::default()
        })
    }

    fn cp_step(&self, batch: &UnifiedArchInput) -> std::result::Result<MultiStep, String> {
        let [group] = batch.groups.as_slice() else {
            return Err("CP prefill expects one eight-rank group".into());
        };
        if !group.decode_kv_lens.is_empty() || group.decode_tokens != 0 {
            return Err("the CP prefill pool accepts prefill rows only".into());
        }
        let mut ranks = vec![OwnerAttnInput::default(); CP_RANKS];
        let mut endpoints = [0; CP_RANKS];
        let mut total = 0u32;
        let ratio = self.0.index_compress_ratio;
        // Keep the compressor's four-token windows on one rank. Rotate the
        // first rank between requests to distribute short terminal segments.
        for (index, &(prefix, append)) in group.prefill_chunk_pairs.iter().enumerate() {
            let end = prefix
                .checked_add(append)
                .ok_or("prefill context overflow")?;
            if append == 0 || end > self.0.parallel.max_model_len {
                return Err(format!("invalid prefill chunk ({prefix}, {append})"));
            }
            total = total
                .checked_add(append)
                .ok_or("prefill row count overflow")?;
            let mut start = prefix;
            for segment in 0..CP_RANKS {
                let rank = (index + segment) % CP_RANKS;
                let limit = if segment + 1 == CP_RANKS {
                    end
                } else {
                    let boundary = u64::from(prefix)
                        + u64::from(append) * (segment as u64 + 1) / CP_RANKS as u64;
                    ((boundary as u32 / ratio) * ratio).max(start)
                };
                if limit > start {
                    ranks[rank].prefill_chunks.push((start, limit - start));
                    ranks[rank].rows += limit - start;
                    if limit == end {
                        endpoints[rank] += 1;
                    }
                }
                start = limit;
            }
        }
        if total == 0
            || total != group.batch_tokens
            || total != group.prefill_tokens
            || total > self.0.parallel.max_batch_tokens
        {
            return Err(format!(
                "invalid CP batch of {total} prefill rows (node budget {})",
                self.0.parallel.max_batch_tokens
            ));
        }
        let mut available_prefixes: Vec<_> =
            group.prefill_chunk_pairs.iter().map(|p| p.0).collect();
        for &prefix in &batch.cp_prefix_broadcast_tokens {
            let pos = available_prefixes
                .iter()
                .position(|&p| p == prefix && p > 0)
                .ok_or("each prefix broadcast must match a distinct request's nonempty prefix")?;
            available_prefixes.swap_remove(pos);
        }
        let width = usize::from(self.0.parallel.tp_size);
        let groups = ranks
            .chunks_exact(width)
            .enumerate()
            .map(|(i, members)| {
                let per_rank_rows: Vec<_> = members.iter().map(|r| r.rows).collect();
                let requests = endpoints[i * width..(i + 1) * width].iter().sum();
                GroupStep {
                    num_tokens: per_rank_rows.iter().sum(),
                    shard_tokens: *per_rank_rows.iter().max().unwrap(),
                    per_rank_rows,
                    owners: Vec::new(),
                    decode_kv_lens: Vec::new(),
                    prefill_chunks: Vec::new(),
                    requests,
                    logits_rows: requests,
                    draft: DraftStep::default(),
                }
            })
            .collect();
        Ok(MultiStep {
            groups,
            ep_rank_tokens: ranks.iter().map(|r| r.rows).max().unwrap(),
            ep_per_rank_tokens: ranks.iter().map(|r| r.rows).collect(),
            cp_ranks: ranks,
            broadcast_prefixes: batch.cp_prefix_broadcast_tokens.clone(),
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
        self.0.eval_checked(
            self.step(batch).expect("invalid MiniMax-M4 target input"),
            slots,
            scratch,
            None,
        )
    }

    fn eval_iter_with_inputs(
        &self,
        batch: &UnifiedArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>,
    ) -> LeafMetrics {
        inputs.clear();
        self.0.eval_checked(
            self.step(batch).expect("invalid MiniMax-M4 target input"),
            slots,
            scratch,
            Some(inputs),
        )
    }
    fn broadcasts_prefill_prefix(&self) -> bool {
        self.0.parallel.attention_layout == AttentionLayout::ContextParallel
    }
    /// MSA2's forced current page and completed index groups make the
    /// necessary work non-linear in the KV total, so `model.work` needs each
    /// decode request's length.
    fn logs_decode_kv_lens(&self) -> bool {
        true
    }
    fn cost_log_manifest(&self) -> CostManifest {
        self.0.cost_log_manifest()
    }
    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.0.kv_cache_layout()
    }
    fn gpus_per_replica(&self) -> u16 {
        self.0.gpus_per_replica()
    }
    fn num_attn_dp_groups(&self) -> u16 {
        self.0.num_attn_dp_groups()
    }
}
