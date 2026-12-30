//! Replicated TP residuals. Each rank projects all rows and sums the partial
//! outputs. The draft retains its own communication path and hidden width.

use kernel::bridge::DType;
use language::batch::{BatchPredicate, RowCountSource};
use language::dsl::{self, program, Approximation, Extent, Tensor};
use op::{CommunicationGroup, ExpertGroup, GemmOutput};

use super::attention::AttentionBlock;
use super::batch::{PACKED_ROWS, ROUTED_ROWS};
use super::ffn::{slots_per_rank, MegaMoeBlock};
use super::model::{Deployment, Ergo, Ffn, GroupStream};

pub(super) struct ReplicatedMoe {
    block: MegaMoeBlock,
    shared_norm: Tensor,
}

pub(super) fn moe(layer: usize, deployment: &Deployment, experts: &ExpertGroup) -> ReplicatedMoe {
    ReplicatedMoe {
        shared_norm: dsl::parameter(
            &format!("layers.{layer}.moe.shared_norm.weight"),
            vec![deployment.hidden.clone()],
            DType::Fp32,
        ),
        block: MegaMoeBlock::new(layer, deployment, experts, slots_per_rank(experts)),
    }
}

impl Ergo<ReplicatedMoe> {
    #[program("forward")]
    pub(super) fn forward(&self) {
        // This layout is one TP group with no pipeline boundary.
        dsl::per_rank_with_local_batch(1, |_| self.forward_group());
    }

    fn forward_group(&self) {
        let prologue = self.prologue.as_ref().expect("replicated embedding");
        let lm_head = self.lm_head.expect("replicated LM head");
        let group = self.deployment.group();
        let mut stream = prologue.normalize(reduce("embed_ar", prologue.lookup(), group));
        for (index, layer) in self.layers.iter().enumerate() {
            stream = dsl::in_layer(index, || {
                let attended = layer.attention.forward_full(stream, group);
                match &layer.ffn {
                    Ffn::Dense(mlp) => {
                        let hidden = reduce("down_ar", mlp.project(attended.hidden), group);
                        mlp.norm
                            .forward("post_ffn_norm", GroupStream { hidden, ..attended })
                    }
                    Ffn::Moe(moe) => moe.forward(attended, group),
                }
            });
        }
        let aux = self
            .draft
            .as_ref()
            .map(|_| self.draft_input(self.round_aux(stream)));
        dsl::output_port("tokens", vec![self.sample(lm_head, stream.hidden)]);
        if let (Some(draft), Some(aux)) = (&self.draft, aux) {
            dsl::output_port("draft_tokens", vec![draft.forward(aux)]);
        }
    }
}

impl AttentionBlock {
    fn forward_full(&self, stream: GroupStream, group: CommunicationGroup) -> GroupStream {
        let qkv = op::gemm(
            "wqkv_gemm",
            stream.hidden,
            self.qkv.transposed(),
            GemmOutput::New,
        );
        let attended = self.attend_qkv(qkv);
        let partial = op::gemm(
            "wo_gemm",
            attended,
            self.output.transposed(),
            GemmOutput::New,
        );
        let hidden = reduce("wo_ar", partial, group);
        self.norm
            .forward("post_attn_norm", GroupStream { hidden, ..stream })
    }
}

impl ReplicatedMoe {
    fn forward(&self, stream: GroupStream, group: CommunicationGroup) -> GroupStream {
        // The router processes the full padded batch. Only the fused L1 measurement uses an EP
        // shard of real tokens. It includes the shared expert and cannot price the two branches
        // independently. Their TP reductions and the post-reduction norm are explicit below.
        let partial = self.block.expert_output(stream.hidden, ROUTED_ROWS);
        dsl::approximate_last_call(Approximation::PriceOnly(
            "one fused MegaMoE measurement per EP shard estimates shared and routed expert compute together",
        ));
        let hidden = combine(partial, self.shared_norm, group);
        self.block
            .norm
            .forward("post_ffn_norm", GroupStream { hidden, ..stream })
    }
}

/// Model IPC up to the 8 MiB message limit using FlashInfer measurements.
/// The one-shot curve on eight B200s covers 64 BF16 rows at width 8192.
/// Switching to two-shot at 65 rows reflects that coverage.
fn reduce(name: &'static str, partial: Tensor, group: CommunicationGroup) -> Tensor {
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
fn combine(partial: Tensor, weight: Tensor, group: CommunicationGroup) -> Tensor {
    let rows = RowCountSource::PaddedTokens;
    let packed = op::approximate_view(
        "expert_partials",
        partial,
        vec![
            Extent::BatchRows(PACKED_ROWS),
            Extent::Fixed(partial.last_dim()),
        ],
        DType::Bf16,
        Approximation::Undefined(
            "the fused result stands for two independent local contributions before TP reduction",
        ),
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
