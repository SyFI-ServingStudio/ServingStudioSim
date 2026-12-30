//! Each TP rank keeps a shard of the residual. The projections gather inputs and scatter outputs.
//! The expert layer spans all projection groups, so its collective runs outside the per-group region.

use kernel::bridge::DType;
use language::batch::RowCountSource;
use language::dsl::{self, program, Approximation, Extent, Tensor};
use op::{ExpertGroup, ExpertParallelGroup, GemmOutput, RowsPerRank};

use super::attention::AttentionBlock;
use super::batch::{
    has_rows, EXPERT_RANK, FUSED_GATHER_ROWS, FUSED_SCATTER_ROWS, GATHERED_ROWS,
    GATHERED_SHARD_ROWS, SCATTERED_ROWS, SCATTERED_SHARD_ROWS, SHARD_ROWS,
};
use super::ffn::{slots_per_rank, DenseMlpBlock, MegaMoeBlock};
use super::model::{Deployment, Ergo, Ffn, GroupStream, Prologue};

/// The projection groups run at the same time and the slowest sets the wall time; a group without rows writes zero.
fn per_group<Output>(groups: usize, region: impl Fn(usize) -> Output) -> Vec<Output> {
    dsl::per_rank_with_local_batch(groups as u32, |group| {
        dsl::when(&has_rows(RowCountSource::PaddedTokens), || {
            region(group as usize)
        })
    })
}

pub(super) fn moe(layer: usize, deployment: &Deployment, experts: &ExpertGroup) -> MegaMoeBlock {
    // The shared expert's norm follows those of this rank's routed experts.
    MegaMoeBlock::new(layer, deployment, experts, slots_per_rank(experts) + 1)
}

impl Ergo<MegaMoeBlock> {
    #[program("forward")]
    pub(super) fn forward(&self) {
        let groups = self.deployment.data_parallel_size as usize;
        let mut streams = match &self.prologue {
            Some(prologue) => per_group(groups, |_| self.embed(prologue)),
            None => (0..groups)
                .map(|group| self.receive_stream(group))
                .collect(),
        };
        let ranks = &self.deployment.row_group;
        for (index, layer) in self.layers.iter().enumerate() {
            streams = dsl::in_layer(self.first_layer + index, || {
                let attend = |group: usize| layer.attention.forward_shard(streams[group], ranks);
                match &layer.ffn {
                    // A dense layer can finish within each group independently.
                    Ffn::Dense(mlp) => {
                        per_group(groups, |group| mlp.forward_shard(attend(group), ranks))
                    }
                    Ffn::Moe(moe) => moe.forward_shards(&per_group(groups, attend)),
                }
            });
        }
        let Some(lm_head) = self.lm_head else {
            // The next stage needs exactly these two streams; bytes sent per token are computed from these ports (`pipeline`).
            dsl::output_port(
                "residual",
                streams.iter().map(|stream| stream.residual).collect(),
            );
            dsl::output_port(
                "hidden",
                streams.iter().map(|stream| stream.hidden).collect(),
            );
            return;
        };
        let aux_hidden = self
            .draft
            .as_ref()
            .map(|_| per_group(groups, |group| self.gather_aux_hidden(streams[group])));
        dsl::output_port(
            "tokens",
            per_group(groups, |group| {
                let hidden = streams[group].hidden;
                let rows = if ranks.rank_count == 1 {
                    hidden
                } else {
                    op::row_all_gather(
                        "final_ag",
                        &[hidden],
                        RowsPerRank::Even(SHARD_ROWS),
                        RowCountSource::PaddedTokens,
                        ranks,
                    )
                };
                self.sample(lm_head, rows)
            }),
        );
        if let (Some(draft), Some(aux_hidden)) = (&self.draft, aux_hidden) {
            dsl::output_port(
                "draft_tokens",
                per_group(groups, |group| draft.forward(aux_hidden[group])),
            );
        }
    }

    /// The two streams from the previous stage (the stage worker counts the transfer).
    fn receive_stream(&self, group: usize) -> GroupStream {
        let receive = |what: &str, dtype: DType| {
            let shape = vec![
                Extent::BatchRows(SHARD_ROWS),
                Extent::Fixed(self.deployment.hidden.clone()),
            ];
            dsl::input_port(&format!("group{group}.{what}"), shape, dtype, false)
        };
        GroupStream {
            residual: receive("residual", DType::Fp32),
            hidden: receive("hidden", DType::Bf16),
        }
    }

    fn embed(&self, prologue: &Prologue) -> GroupStream {
        let group = &self.deployment.row_group;
        let embedded = prologue.lookup();
        let shard = if group.rank_count == 1 {
            dsl::view_with_rows(embedded, SHARD_ROWS, "embedded_shard")
        } else {
            op::row_reduce_scatter(
                "embed_rs",
                embedded,
                RowsPerRank::Even(SHARD_ROWS),
                SHARD_ROWS,
                group,
            )
        };
        prologue.normalize(shard)
    }

    fn gather_aux_hidden(&self, stream: GroupStream) -> Tensor {
        let group = &self.deployment.row_group;
        let rounded = self.round_aux(stream);
        let gathered = if group.rank_count == 1 {
            rounded
        } else {
            op::repeat("aux_gather", self.num_aux_layers, || {
                op::row_all_gather(
                    "row_all_gather",
                    &[rounded],
                    RowsPerRank::Even(SHARD_ROWS),
                    RowCountSource::PaddedTokens,
                    group,
                )
            })
        };
        self.draft_input(gathered)
    }
}

impl AttentionBlock {
    fn forward_shard(&self, stream: GroupStream, group: &ExpertParallelGroup) -> GroupStream {
        let qkv = self.project_in(stream.hidden, group);
        let attended = self.attend_qkv(qkv);
        let hidden = self.project_out(attended, group);
        self.norm
            .forward("post_attn_norm", GroupStream { hidden, ..stream })
    }

    /// Each rank's rows → Q, K, V of all rows (this rank's heads).
    fn project_in(&self, normed: Tensor, group: &ExpertParallelGroup) -> Tensor {
        let project = |rows: Tensor| {
            let qkv = op::gemm("wqkv_gemm", rows, self.qkv.transposed(), GemmOutput::New);
            dsl::view_with_rows(qkv, RowCountSource::PaddedTokens, "wqkv_output")
        };
        if group.rank_count == 1 {
            return project(dsl::view_with_rows(normed, GATHERED_ROWS, "wqkv_input"));
        }
        let gathered = dsl::when(&has_rows(GATHERED_ROWS), || {
            project(op::row_all_gather(
                "wqkv_ag",
                &[normed],
                RowsPerRank::Even(GATHERED_SHARD_ROWS),
                GATHERED_ROWS,
                group,
            ))
        });
        let fuses = has_rows(FUSED_GATHER_ROWS);
        let fused = dsl::when(&fuses, || {
            op::fused_all_gather_gemm(
                "wqkv_fused_ag",
                normed,
                self.qkv,
                FUSED_GATHER_ROWS,
                RowCountSource::PaddedTokens,
                group,
            )
        });
        dsl::select(&fuses, fused, gathered, "qkv")
    }

    /// Attention output of all rows → each rank's rows.
    fn project_out(&self, attended: Tensor, group: &ExpertParallelGroup) -> Tensor {
        let project = || {
            op::gemm(
                "wo_gemm",
                dsl::view_with_rows(attended, SCATTERED_ROWS, "wo_input"),
                self.output.transposed(),
                GemmOutput::New,
            )
        };
        if group.rank_count == 1 {
            return dsl::view_with_rows(project(), SHARD_ROWS, "attention_output");
        }
        let scattered = dsl::when(&has_rows(SCATTERED_ROWS), || {
            op::row_reduce_scatter(
                "wo_rs",
                project(),
                RowsPerRank::Even(SCATTERED_SHARD_ROWS),
                SHARD_ROWS,
                group,
            )
        });
        let fuses = has_rows(FUSED_SCATTER_ROWS);
        let fused = dsl::when(&fuses, || {
            op::fused_gemm_reduce_scatter(
                "wo_fused_rs",
                attended,
                self.output,
                FUSED_SCATTER_ROWS,
                SHARD_ROWS,
                group,
            )
        });
        dsl::select(&fuses, fused, scattered, "attention_output")
    }
}

impl DenseMlpBlock {
    fn forward_shard(&self, stream: GroupStream, group: &ExpertParallelGroup) -> GroupStream {
        let each_shard = RowsPerRank::Even(SHARD_ROWS);
        let rows = if group.rank_count == 1 {
            dsl::view_with_rows(stream.hidden, RowCountSource::PaddedTokens, "mlp_input")
        } else {
            op::row_all_gather(
                "up_ag",
                &[stream.hidden],
                each_shard,
                RowCountSource::PaddedTokens,
                group,
            )
        };
        let narrowed = self.project(rows);
        let hidden = if group.rank_count == 1 {
            dsl::view_with_rows(narrowed, SHARD_ROWS, "mlp_output")
        } else {
            op::row_reduce_scatter("down_rs", narrowed, each_shard, SHARD_ROWS, group)
        };
        self.norm
            .forward("post_ffn_norm", GroupStream { hidden, ..stream })
    }
}

impl MegaMoeBlock {
    fn forward_shards(&self, streams: &[GroupStream]) -> Vec<GroupStream> {
        let output = dsl::on_batch(EXPERT_RANK, || {
            let stream = streams[0];
            dsl::one_rank_for_all(
                "moe_rank",
                stream.hidden,
                Approximation::PriceOnly(
                    "every EP rank runs this on its own rows; one rank is priced",
                ),
            );
            let own_rows = |tensor: Tensor, local: &str| {
                dsl::view_with_rows(tensor, RowCountSource::PaddedTokens, local)
            };
            self.forward_rank(GroupStream {
                residual: own_rows(stream.residual, "moe_residual"),
                hidden: own_rows(stream.hidden, "moe_input"),
            })
        });
        streams
            .iter()
            .map(|_| GroupStream {
                residual: dsl::view_with_rows(output.residual, SHARD_ROWS, "residual"),
                hidden: dsl::view_with_rows(output.hidden, SHARD_ROWS, "next_input"),
            })
            .collect()
    }

    fn forward_rank(&self, stream: GroupStream) -> GroupStream {
        let hidden = self.expert_output(stream.hidden, RowCountSource::Tokens);
        self.norm
            .forward("post_ffn_norm", GroupStream { hidden, ..stream })
    }
}
