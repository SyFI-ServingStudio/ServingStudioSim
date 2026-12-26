//! The M4 target alone (`draft_tokens = 0`) behind the ordinary iter-wise
//! interface: the chunked-prefill worker's face of the TP/DP/owner and
//! context-parallel prefill archs, and the stage graph [`super::pp`] runs. One
//! decode row per request.

use super::*;
use crate::arch::contract::{
    IterwiseUnifiedModel, PrefixRedistribution, SpeculativeArchGroupInput, SpeculativeDecodeInput,
    UnifiedArchInput,
};

pub struct MinimaxM4TargetModel(pub MinimaxM4Model);

impl MinimaxM4TargetModel {
    pub(super) fn step(&self, batch: &UnifiedArchInput) -> std::result::Result<MultiStep, String> {
        if self.0.parallel.draft_tokens != 0 {
            return Err("the target-only face runs a model built with draft_tokens 0".into());
        }
        if self.0.parallel.attention == AttentionPlacement::ContextParallel {
            return self.context_parallel_step(batch);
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
        let mut step = self.0.normalize(&SpeculativeArchInput {
            draft_tokens: 0,
            groups,
            tokens_per_source_rank: batch.tokens_per_source_rank.clone(),
            dsa_cp: Vec::new(),
        })?;
        let longest = batch.groups.iter().flat_map(|g| &g.prefill_chunk_pairs);
        let longest = longest.map(|&(prefix, _)| prefix).max().unwrap_or(0);
        for &read in &batch.redistributed_prefix_tokens {
            if self.0.prefix_redistribute.is_none() || read > longest {
                return Err(format!(
                    "a tier read of {read} tokens fits no request's prefix, or this layout \
                     redistributes none"
                ));
            }
        }
        step.redistributed_prefixes = batch.redistributed_prefix_tokens.clone();
        Ok(step)
    }

    /// Splits one attention group's prefill batch over the context-parallel
    /// ranks ([`split_chunks`]); only the rank a chunk ends on samples.
    fn context_parallel_step(
        &self,
        batch: &UnifiedArchInput,
    ) -> std::result::Result<MultiStep, String> {
        let p = &self.0.parallel;
        let [group] = batch.groups.as_slice() else {
            return Err("context-parallel prefill is one attention group".into());
        };
        if !group.decode_kv_lens.is_empty() || group.decode_tokens != 0 {
            return Err("context-parallel prefill runs prefill rows only".into());
        }
        let mut total = 0u32;
        for &(prefix, append) in &group.prefill_chunk_pairs {
            let end = prefix.checked_add(append);
            if append == 0 || end.is_none_or(|end| end > p.max_model_len) {
                return Err(format!("invalid prefill chunk ({prefix}, {append})"));
            }
            total = total.saturating_add(append);
        }
        if total == 0
            || total != group.batch_tokens
            || total != group.prefill_tokens
            || total > p.max_batch_tokens
        {
            return Err(format!(
                "{total} prefill rows do not make the declared batch of {} (budget {})",
                group.batch_tokens, p.max_batch_tokens
            ));
        }
        let mut resident: Vec<u32> = group.prefill_chunk_pairs.iter().map(|c| c.0).collect();
        for &prefix in &batch.redistributed_prefix_tokens {
            let request = resident.iter().position(|&r| r == prefix && prefix > 0);
            let request = request.ok_or_else(|| {
                format!("prefix broadcast of {prefix} tokens matches no request's prefix")
            })?;
            resident.swap_remove(request);
        }
        let (ranks, chunk_ends) = split_chunks(
            &group.prefill_chunk_pairs,
            usize::from(p.ep_size()),
            self.0.index_compress_ratio,
        );
        let tp = usize::from(p.tp_size);
        let groups = ranks
            .chunks_exact(tp)
            .zip(chunk_ends.chunks_exact(tp))
            .map(|(ranks, chunk_ends)| {
                let per_rank_rows: Vec<u32> = ranks.iter().map(|r| r.rows).collect();
                let requests = chunk_ends.iter().sum();
                GroupStep {
                    num_tokens: per_rank_rows.iter().sum(),
                    shard_tokens: per_rank_rows.iter().copied().max().unwrap_or(0),
                    per_rank_rows,
                    owners: Vec::new(),
                    decode_kv_lens: Vec::new(),
                    prefill_chunks: Vec::new(),
                    logits_rows: requests,
                    requests,
                    draft: DraftStep::default(),
                }
            })
            .collect();
        Ok(MultiStep {
            groups,
            ep_rank_tokens: ranks.iter().map(|r| r.rows).collect(),
            hisparse: Vec::new(),
            context_parallel: MinimaxM4AttnCpTpWorkletInput { ranks },
            redistributed_prefixes: batch.redistributed_prefix_tokens.clone(),
        })
    }
}

/// Each chunk `(prefix, append)` as `ranks` equal contiguous segments, their
/// boundaries rounded down to the index compressor's window (`ratio` tokens)
/// so no window spans two ranks. The first rank rotates per request, which
/// spreads the uneven segments. Returns each rank's segments and the number
/// of chunks that end on it.
fn split_chunks(chunks: &[(u32, u32)], ranks: usize, ratio: u32) -> (Vec<CpRankInput>, Vec<u32>) {
    let mut out = vec![CpRankInput::default(); ranks];
    let mut chunk_ends = vec![0; ranks];
    for (request, &(prefix, append)) in chunks.iter().enumerate() {
        let end = prefix + append;
        let mut start = prefix;
        for segment in 1..=ranks {
            let stop = if segment == ranks {
                end
            } else {
                let even = (u64::from(append) * segment as u64 / ranks as u64) as u32;
                ((prefix + even) / ratio * ratio).max(start)
            };
            if stop > start {
                let rank = (request + segment - 1) % ranks;
                out[rank].prefill_chunks.push((start, stop - start));
                out[rank].rows += stop - start;
                chunk_ends[rank] += u32::from(stop == end);
                start = stop;
            }
        }
    }
    (out, chunk_ends)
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

    fn prefix_redistribution(&self) -> PrefixRedistribution {
        self.0.parallel.prefix_redistribution()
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

#[cfg(test)]
mod tests {
    use super::split_chunks;

    /// Segments tile each chunk in order, never split a compressor window,
    /// and start one rank later per request.
    #[test]
    fn chunks_split_on_index_windows_and_rotate_over_the_ranks() {
        let (ranks, ends) = split_chunks(&[(100, 64), (6, 17), (40, 1)], 8, 4);
        assert_eq!(ranks[0].prefill_chunks, [(100, 8), (20, 3)]);
        assert_eq!(ranks[7].prefill_chunks, [(156, 8), (16, 4)]);
        // The one-row chunk is its last segment.
        assert_eq!(ranks[1].prefill_chunks.last(), Some(&(40, 1)));
        assert_eq!(ranks.iter().map(|r| r.rows).sum::<u32>(), 64 + 17 + 1);
        assert_eq!(ends.iter().sum::<u32>(), 3);
        assert_eq!((ends[7], ends[0], ends[1]), (1, 1, 1));
        let mut second: Vec<(u32, u32)> = ranks
            .iter()
            .flat_map(|r| r.prefill_chunks.iter().copied())
            .filter(|c| (6..23).contains(&c.0))
            .collect();
        second.sort_unstable();
        let mut next = 6;
        for (start, rows) in second {
            assert_eq!(start, next);
            assert!(start == 6 || start % 4 == 0);
            next = start + rows;
        }
        assert_eq!(next, 6 + 17);
    }
}
