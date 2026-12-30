//! Replicated TP residuals. Each rank projects all rows and sums the partial
//! outputs. The draft retains its own communication path and hidden width.

use kernel::bridge::DType;
use language::batch::{BatchPredicate, RowCountSource};
use language::dsl::{self, Approximation, Extent, Tensor};
use op::CommunicationGroup;

use super::batch::PACKED_ROWS;

/// SGLang GroupCoordinator uses custom IPC up to 8 MiB. The measured
/// one-shot curve on eight B200s covers 64 BF16 rows at width 8192.
/// The switch to two-shot at 65 rows reflects coverage of that curve.
pub(super) fn reduce(name: &'static str, partial: Tensor, group: CommunicationGroup) -> Tensor {
    let rows = dsl::tensor_info(partial).row_count_source();
    let limit = (8 * 1024 * 1024) / (2 * partial.last_dim().get());
    let small = BatchPredicate::row_count_at_most(rows, 64);
    let ipc = BatchPredicate::row_count_at_most(rows, limit);
    dsl::call_prefix(name, || {
        dsl::if_else(
            &small,
            "sum",
            || op::fused_all_reduce("oneshot", partial, group, 64),
            || {
                dsl::if_else(
                    &ipc,
                    "large_sum",
                    || op::fused_all_reduce("twoshot", partial, group, limit),
                    || op::all_reduce("nccl", partial, group),
                )
            },
        )
    })
}

/// An extend reduces the two expert outputs separately. Verification packs
/// them into one contiguous message, so the backend sees twice the rows.
pub(super) fn combine(partial: Tensor, weight: Tensor, group: CommunicationGroup) -> Tensor {
    let rows = RowCountSource::PaddedTokens;
    let packed = op::approximate_view(
        "expert_partials", partial, vec![Extent::BatchRows(PACKED_ROWS), Extent::Fixed(partial.last_dim())],
        DType::Bf16, Approximation::PriceOnly("MegaMoE prices one EP shard, standing in for the two local TP contributions before reduction"),
    );
    let split = |tensor| {
        (
            dsl::view_leading_rows(tensor, rows, "shared"),
            dsl::view_rows_after(tensor, rows, rows, "routed"),
        )
    };
    let (shared, routed) = dsl::if_else(
        &BatchPredicate::has_prefill(),
        "expert_sums",
        || {
            let (shared, routed) = split(packed);
            (
                reduce("shared_ar", shared, group),
                reduce("routed_ar", routed, group),
            )
        },
        || split(reduce("packed_ar", packed, group)),
    );
    let normed = op::rms_norm("shared_out_norm", shared, weight, None);
    dsl::omitted_writer(
        "expert_sum",
        &[normed, routed],
        normed.shape(),
        normed.dtype(),
        "the addition is fused into the shared output norm and carries no separate charge",
    )
}
