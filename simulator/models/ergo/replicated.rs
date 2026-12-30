//! Replicated TP residuals. Each rank projects all rows and sums the partial
//! outputs. The draft retains its own communication path and hidden width.

use kernel::bridge::DType;
use language::batch::{BatchPredicate, RowCountSource};
use language::dsl::{self, program, Approximation, Extent, Tensor};
use kernel::Dim;
use op::{AllReducePath, CommunicationGroup, ExpertGroup, GemmOutput};

use super::attention::AttentionBlock;
use super::batch::{PACKED_ROWS, ROUTED_ROWS, SHARD_ROWS};
use super::config::{ExpertExchange, EXCHANGE_ROWS_PER_LAUNCH};
use super::ffn::{slots_per_rank, MegaMoeBlock, ReluSquaredMlp, RoutedExperts};
use super::model::{Deployment, Ergo, Ffn, GroupStream, SandwichNorm};

pub(super) struct ReplicatedMoe {
    experts: Experts,
    shared_norm: Tensor,
}

/// See [`ExpertExchange`].
enum Experts {
    AllReduceAfter(MegaMoeBlock),
    InMoeKernel(ExchangingMoe),
}

struct ExchangingMoe {
    shared: ReluSquaredMlp,
    routed: RoutedExperts,
    /// A step can need more launches than one.
    splits_a_step: bool,
    norm: SandwichNorm,
}

/// Each row's shared and routed expert output, summed over the ranks.
struct ExpertSums {
    shared: Tensor,
    routed: Tensor,
}

/// Whether a rank's `own_rows` take several launches of the kernel that exchanges the experts' rows.
pub(super) fn exceeds_one_launch(own_rows: u32) -> bool {
    own_rows > EXCHANGE_ROWS_PER_LAUNCH
}

pub(super) fn moe(layer: usize, deployment: &Deployment, experts: &ExpertGroup) -> ReplicatedMoe {
    let shared_norm = dsl::parameter(
        &format!("layers.{layer}.moe.shared_norm.weight"),
        vec![deployment.hidden.clone()],
        DType::Fp32,
    );
    let experts = match deployment.expert_exchange {
        ExpertExchange::AllReduceAfterExperts => Experts::AllReduceAfter(MegaMoeBlock::new(layer, deployment, experts, slots_per_rank(experts))),
        ExpertExchange::InMoeKernel => {
            let per_launch = ExpertGroup { max_rows_per_rank: experts.max_rows_per_rank.min(EXCHANGE_ROWS_PER_LAUNCH), ..experts.clone() };
            Experts::InMoeKernel(ExchangingMoe {
                shared: ReluSquaredMlp::new(layer, deployment, "moe.shared_", ["shared_up", "shared_relu2", "shared_down"],
                    Dim::param("shared_intermediate", deployment.model.shared_intermediate_size)),
                routed: RoutedExperts::new(layer, deployment, &per_launch, slots_per_rank(experts)),
                splits_a_step: exceeds_one_launch(experts.max_rows_per_rank),
                norm: SandwichNorm::new(&format!("layers.{layer}.post_ffn_norm"), deployment),
            })
        }
    };
    ReplicatedMoe { experts, shared_norm }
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
        let sum = TensorParallelSum { group: self.deployment.group(), path: self.deployment.all_reduce };
        let mut stream = prologue.normalize(reduce("embed_ar", prologue.lookup(), sum));
        for (index, layer) in self.layers.iter().enumerate() {
            stream = dsl::in_layer(index, || {
                let attended = layer.attention.forward_full(stream, sum);
                match &layer.ffn {
                    Ffn::Dense(mlp) => {
                        let hidden = reduce("down_ar", mlp.project(attended.hidden), sum);
                        mlp.norm
                            .forward("post_ffn_norm", GroupStream { hidden, ..attended })
                    }
                    Ffn::Moe(moe) => moe.forward(attended, sum),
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
    fn forward_full(&self, stream: GroupStream, sum: TensorParallelSum) -> GroupStream {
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
        let hidden = reduce("wo_ar", partial, sum);
        self.norm
            .forward("post_attn_norm", GroupStream { hidden, ..stream })
    }
}

impl ReplicatedMoe {
    fn forward(&self, stream: GroupStream, sum: TensorParallelSum) -> GroupStream {
        let (ExpertSums { shared, routed }, norm) = match &self.experts {
            Experts::AllReduceAfter(block) => {
                // The router processes the full padded batch. Only the fused L1 measurement uses an EP
                // shard of real tokens. It includes the shared expert and cannot price the two branches
                // independently. Their TP reductions and the post-reduction norm are explicit below.
                let partial = block.expert_output(stream.hidden, ROUTED_ROWS);
                dsl::approximate_last_call(Approximation::PriceOnly(
                    "one fused MegaMoE measurement per EP shard estimates shared and routed expert compute together",
                ));
                (reduce_expert_outputs(partial, sum), &block.norm)
            }
            Experts::InMoeKernel(moe) => (moe.forward(stream.hidden, sum), &moe.norm),
        };
        let normed = op::rms_norm("shared_out_norm", shared, self.shared_norm, None);
        let hidden = dsl::omitted_writer(
            "expert_sum",
            &[normed, routed],
            normed.shape(),
            normed.dtype(),
            "the addition is fused into the shared output norm and carries no separate charge",
        );
        norm.forward("post_ffn_norm", GroupStream { hidden, ..stream })
    }
}

impl ExchangingMoe {
    /// SGLang's `forward_ergo_mega_moe`: a rank routes its share of the padded rows. The router gives graph padding no experts
    /// (`srt/layers/moe/topk.py`, `num_token_non_padded`), so the expert kernel is priced for the real rows: in SGLang's B300 capture a step
    /// padded to 8 requests spends 5.7 ms in it with one request and 10.7 ms with eight. The other launches of one step are priced as one.
    fn forward(&self, hidden: Tensor, sum: TensorParallelSum) -> ExpertSums {
        let shared = reduce("shared_ar", self.shared.project(hidden), sum);
        let gathered = self.routed.gathered_output(dsl::view_with_rows(hidden, SHARD_ROWS, "own_rows"), ROUTED_ROWS, RowCountSource::PaddedTokens);
        if !self.splits_a_step {
            return ExpertSums { shared, routed: gathered };
        }
        // Every launch writes to the same buffer, so with several of them each result is copied out.
        let routed = dsl::if_else(
            &BatchPredicate::row_count_at_most(SHARD_ROWS, EXCHANGE_ROWS_PER_LAUNCH),
            "gathered_rows",
            || gathered,
            || op::elementwise("gathered_copy", &[gathered], vec![gathered.last_dim()], DType::Bf16),
        );
        ExpertSums { shared, routed }
    }
}

/// The ranks a sum runs over, and what it runs on.
#[derive(Clone, Copy)]
struct TensorParallelSum {
    group: CommunicationGroup,
    path: AllReducePath,
}

/// Model IPC up to the 8 MiB message limit using FlashInfer measurements.
/// The one-shot curve on eight B200s covers 64 BF16 rows at width 8192.
/// Switching to two-shot at 65 rows reflects that coverage. Without FlashInfer's kernels
/// one backend takes every size.
fn reduce(name: &'static str, partial: Tensor, sum: TensorParallelSum) -> Tensor {
    let TensorParallelSum { group, path } = sum;
    if path == AllReducePath::Communicator {
        return op::all_reduce(name, partial, group);
    }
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
fn reduce_expert_outputs(partial: Tensor, sum: TensorParallelSum) -> ExpertSums {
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
                reduce("shared_ar", shared, sum),
                reduce("routed_ar", routed, sum),
            )
        },
        || split(reduce("packed_ar", packed, sum)),
    );
    ExpertSums { shared, routed }
}
