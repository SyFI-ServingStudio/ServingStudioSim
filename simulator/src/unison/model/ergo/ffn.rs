//! FFN 子层：第 0 层是切在投影组上的 dense ReLU² MLP，其余层是切在全部 EP rank 上的 MegaMoE。子层输出的夹心 norm 也在这里，
//! 它同时写出下一层 attention 的输入（最后一层写出 LM head 的输入）。

use crate::timing::bridge::DType;
use crate::timing::Dim;
use crate::unison::batch::RowCountSource;
use crate::unison::dsl::{self, Approximation, Tensor};
use crate::unison::op::{self, ExpertGroup, GemmOutput, Relu2SharedExperts, RowsPerRank};

use super::batch::{EXPERT_RANK, SHARD_ROWS};
use super::model::{Deployment, GroupStream, SandwichNorm};

pub struct DenseMlpBlock {
    deployment: Deployment,
    intermediate: Dim,
    up: Tensor,
    down: Tensor,
    norm: SandwichNorm,
}

impl DenseMlpBlock {
    pub fn new(layer: usize, deployment: &Deployment) -> Self {
        let hidden = deployment.hidden.clone();
        let intermediate = Dim::param("dense_intermediate", deployment.model.first_dense_intermediate_size) / Dim::param("tp", deployment.tensor_parallel_size);
        let weight = |name: &str, shape: Vec<Dim>| dsl::parameter(&format!("layers.{layer}.mlp.{name}.weight"), shape, DType::Bf16);
        DenseMlpBlock {
            up: weight("up", vec![intermediate.clone(), hidden.clone()]),
            down: weight("down", vec![hidden, intermediate.clone()]),
            norm: SandwichNorm::new(&format!("layers.{layer}.post_ffn_norm"), deployment),
            intermediate,
            deployment: deployment.clone(),
        }
    }

    /// 一个投影组的 MLP。这里的通信没有融合的路。
    pub fn forward(&self, stream: GroupStream) -> GroupStream {
        let group = &self.deployment.row_group;
        let each_shard = RowsPerRank::Even(SHARD_ROWS);
        let rows = if group.rank_count == 1 {
            dsl::view_with_rows(stream.hidden, RowCountSource::PaddedTokens, "mlp_input")
        } else {
            op::row_all_gather("up_ag", &[stream.hidden], each_shard, RowCountSource::PaddedTokens, group)
        };
        let widened = op::gemm("up_proj", rows, self.up.transposed(), GemmOutput::New);
        let activated = op::elementwise("relu2", &[widened], vec![self.intermediate.clone()], DType::Bf16);
        let narrowed = op::gemm("down_proj", activated, self.down.transposed(), GemmOutput::New);
        let output = if group.rank_count == 1 {
            dsl::view_with_rows(narrowed, SHARD_ROWS, "mlp_output")
        } else {
            op::row_reduce_scatter("down_rs", narrowed, each_shard, SHARD_ROWS, group)
        };
        self.norm.forward("post_ffn_norm", GroupStream { hidden: output, ..stream })
    }
}

/// MoE 层：routed 专家 MXFP4（激活 MXFP8），共享专家 bf16，融合在同一次发射里。
///
/// 每个 EP rank 带着自己的残差行进来，MegaMoE 在组内同步，各 rank 补齐到同样的行数，所以整层只写一份，不在 rank 区域里。
pub struct MegaMoeBlock {
    experts: ExpertGroup,
    router: Tensor,
    /// 这个 rank 的专家：[槽位 · 2 · intermediate, hidden]，和每个专家输出 norm 的 scale。
    experts_weight: Tensor,
    output_norm: Tensor,
    shared: Relu2SharedExperts,
    norm: SandwichNorm,
}

impl MegaMoeBlock {
    pub fn new(layer: usize, deployment: &Deployment, experts: &ExpertGroup) -> Self {
        let weight = |name: &str, shape: Vec<Dim>, dtype: DType| dsl::parameter(&format!("layers.{layer}.moe.{name}.weight"), shape, dtype);
        let hidden = deployment.hidden.clone();
        let slots_per_rank = Dim::param("expert_slots", experts.physical_slots()) / experts.rank_count;
        let shared_intermediate = Dim::param("shared_intermediate", deployment.model.shared_intermediate_size);
        MegaMoeBlock {
            router: weight("router", vec![Dim::param("experts", experts.num_experts), hidden.clone()], DType::Bf16),
            experts_weight: weight("experts", vec![slots_per_rank.clone() * experts.intermediate.clone() * 2, hidden.clone()], DType::Mxfp4E2m1),
            output_norm: weight("output_norm", vec![slots_per_rank + 1, hidden.clone()], DType::Fp32),
            shared: Relu2SharedExperts {
                count: 1,
                weight: weight("shared", vec![shared_intermediate.clone() * 2, hidden], DType::Bf16),
                intermediate: shared_intermediate,
            },
            norm: SandwichNorm::new(&format!("layers.{layer}.post_ffn_norm"), deployment),
            experts: experts.clone(),
        }
    }

    pub fn forward(&self, streams: &[GroupStream]) -> Vec<GroupStream> {
        let output = dsl::on_batch(EXPERT_RANK, || {
            let stream = streams[0];
            dsl::one_rank_for_all("moe_rank", stream.hidden, Approximation::PriceOnly("every EP rank runs this on its own rows; one rank is priced"));
            let own_rows = |tensor: Tensor, local: &str| dsl::view_with_rows(tensor, RowCountSource::PaddedTokens, local);
            self.moe(GroupStream { residual: own_rows(stream.residual, "moe_residual"), hidden: own_rows(stream.hidden, "moe_input") })
        });
        streams.iter()
            .map(|_| GroupStream {
                residual: dsl::view_with_rows(output.residual, SHARD_ROWS, "residual"),
                hidden: dsl::view_with_rows(output.hidden, SHARD_ROWS, "next_input"),
            })
            .collect()
    }

    fn moe(&self, stream: GroupStream) -> GroupStream {
        let logits = op::gemm_fp32_output("router", stream.hidden, self.router);
        // logits 是 fp32；L1 的 top-k 只测了 bf16 的，按它计价（原 arch 同）。
        let selected = op::moe_fused_topk("topk", logits, self.experts.experts_per_token, DType::Bf16);
        dsl::approximate_last_call(Approximation::PriceOnly("the logits are fp32; the top-k is only measured on bf16"));
        // 共享专家读没量化的那份。
        let quantized = op::approximate_dtype("moe_input_mxfp8", stream.hidden, DType::Mxfp8E4m3, Approximation::PriceOnly("the quantization to MXFP8 is not priced"));
        let output = op::mega_moe_relu2_postnorm("mega_moe", quantized, stream.hidden, selected, self.experts_weight, self.output_norm, &self.shared, &self.experts);
        self.norm.forward("post_ffn_norm", GroupStream { hidden: output, ..stream })
    }
}
