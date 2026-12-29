//! From a confirmed batch to the model's input.

use contract::{ArchGroupInput, UnifiedArchInput};
use ledger::Batch;

pub(super) fn model_input(batch: &Batch, ranks: usize) -> UnifiedArchInput {
    let mut groups = vec![ArchGroupInput::default(); ranks];
    for chunk in batch.prefill() {
        let group = &mut groups[chunk.rank];
        group.prefill_chunk_pairs.push((chunk.from, chunk.rows));
        group.prefill_tokens += chunk.rows;
    }
    for row in batch.decode() {
        let group = &mut groups[row.rank];
        group.decode_kv_lens.push(row.context);
        group.total_kv_len += row.context;
        group.decode_tokens += 1;
    }
    for group in &mut groups {
        group.batch_tokens = group.prefill_tokens + group.decode_tokens;
    }
    let tokens_per_source_rank = if ranks > 1 {
        groups.iter().map(|group| group.batch_tokens).collect()
    } else {
        Vec::new()
    };
    UnifiedArchInput {
        groups,
        tokens_per_source_rank,
        ..UnifiedArchInput::default()
    }
}
