//! How a TP group turns logits split by vocabulary into whole rows it can sample.

use kernel::kernels::FixedCollectiveOp;
use language::batch::BatchPredicate;
use language::dsl::{self, Approximation, Extent, Tensor};
use op::{self, CommunicationGroup, MessageRows};

/// Which rows a rank samples, and how their whole vocabulary reaches it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LogitsExchange {
    /// vLLM's batch-sharded sampling: an all-to-all gives each rank whole rows of its share of the requests, and the token ids are gathered.
    #[default]
    TradeForRequests,
    /// SGLang without `--enable-tp-lm-head-all-to-all`: an all-gather gives every rank all the rows, and every rank samples all of them.
    GatherOnEveryRank,
}

/// (read, written) bytes of one unit of the layout copy: a row of 8192 BF16 values, a width the strided copy is measured at.
const COPY_UNIT_BYTES: (u32, u32) = (16_384, 16_384);

/// [`LogitsExchange::GatherOnEveryRank`]: [rows, V/ranks] on each rank become [rows, V] on every rank.
///
/// The all-gather leaves the shards one after another, [ranks, rows, V/ranks], and `movedim(0, 1).reshape(…)` copies them into rows. A
/// single row is already contiguous, so nothing is copied (SGLang `srt/distributed/parallel_state.py`, `GroupCoordinator.all_gather`).
/// The deployment names the backends of `{prefix}logits_all_gather` and `{prefix}logits_layout_copy`.
pub fn gather_logits(prefix: &str, shard: Tensor, group: CommunicationGroup) -> Tensor {
    if group.rank_count == 1 {
        return shard;
    }
    let rows = dsl::tensor_info(shard).row_count_source();
    let shards = op::fixed_collective(&format!("{prefix}logits_all_gather"), FixedCollectiveOp::AllGather, &[shard], MessageRows::ThisBatch, group, vec![])[0];
    let gathered = op::approximate_view(&format!("{prefix}gathered_logits"), shards, vec![Extent::BatchRows(rows), Extent::Fixed(shard.last_dim() * group.rank_count)],
        shard.dtype(), Approximation::PriceOnly("the exchange before records what one rank sends; this is what it receives from all of them"));
    dsl::if_else(
        &BatchPredicate::row_count_at_most(rows, 1).negated(),
        &format!("{prefix}logits"),
        || op::elementwise_in_units(&format!("{prefix}logits_layout_copy"), &[gathered], vec![gathered.last_dim()], gathered.dtype(), COPY_UNIT_BYTES),
        || gathered,
    )
}
