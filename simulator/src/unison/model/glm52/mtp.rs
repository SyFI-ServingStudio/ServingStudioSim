//! The two ends of the MTP layer around its decoder layer, from one rank's view: combining the inputs (token embedding and previous
//! hidden) and the sampling head.

use crate::unison::model::glm52::config::Glm52ModelCfg;
use crate::timing::bridge::DType;
use crate::timing::Dim;
use crate::unison::batch::RowCountSource;
use crate::unison::dsl::{self, Approximation, Extent, Tensor};
use crate::unison::op::{self, GemmOutput};

use super::tensor_parallel::Hidden;

pub struct MtpEnds {
    embedding: Tensor,
    embedding_norm: Tensor,
    previous_hidden_norm: Tensor,
    combine: Tensor,
    head_norm: Tensor,
    lm_head: Tensor,
    hidden: Dim,
}

fn linear(name: &str, input: Tensor, weight: Tensor) -> Tensor {
    let input = op::approximate_dtype(&format!("{name}_input"), input, weight.dtype(), Approximation::PriceOnly("the quantization of this input is not priced"));
    op::gemm(name, input, weight.transposed(), GemmOutput::New)
}

impl MtpEnds {
    /// lm_head is this rank's shard [vocab / tp, hidden].
    pub fn new(layer: usize, model: &Glm52ModelCfg, linear_dtype: DType, lm_head: Tensor) -> Self {
        let hidden = model.hidden_dim.clone();
        let weight = |name: &str, shape: Vec<Dim>, dtype: DType| dsl::parameter(&format!("layers.{layer}.mtp.{name}.weight"), shape, dtype);
        MtpEnds {
            embedding: weight("embedding", vec![model.vocab_size.clone(), hidden.clone()], DType::Bf16),
            embedding_norm: weight("embedding_norm", vec![hidden.clone()], DType::Bf16),
            previous_hidden_norm: weight("previous_hidden_norm", vec![hidden.clone()], DType::Bf16),
            combine: weight("combine", vec![hidden.clone(), 2 * hidden.clone()], linear_dtype),
            head_norm: weight("head_norm", vec![hidden.clone()], DType::Bf16),
            lm_head,
            hidden,
        }
    }

    /// Returns the decoder layer's input [Tokens, hidden].
    pub fn combine_inputs(&self, previous_hidden: Tensor) -> Tensor {
        let row = |width: Dim| vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(width)];
        // Token ids and positions are 8 bytes each, written here as two 4-byte Fp32 values. vLLM's speculator writes both in one launch
        // before each pass; the previous pass's sampled tokens that it reads are not recorded.
        let token_ids = dsl::omitted_writer("mtp.prepare_token_ids", &[], row(Dim::lit(2)), DType::Fp32, "writes this pass's input ids: the tokens the target or the previous pass sampled");
        let embedded = op::embedding_with_token_ids("mtp.token_embedding", token_ids, self.embedding);
        let positions = dsl::omitted_writer("mtp.prepare_positions", &[], row(Dim::lit(2)), DType::Fp32, "writes this pass's positions, in the launch that writes its input ids");
        let embedded = op::elementwise("mtp.position_zero_mask", &[embedded, positions], vec![self.hidden.clone()], DType::Bf16);
        let embedded = op::rms_norm("mtp.embedding_norm", embedded, self.embedding_norm, None);
        let previous = op::rms_norm("mtp.previous_hidden_norm", previous_hidden, self.previous_hidden_norm, None);
        let packed = op::elementwise("mtp.concat", &[embedded, previous], vec![2 * self.hidden.clone()], DType::Bf16);
        linear("mtp.combine", packed, self.combine)
    }

    /// Only the last row of each request enters the sampling head.
    pub fn logits(&self, output: Hidden) -> Tensor {
        let endpoint = |value: Tensor, name: &str| dsl::view_with_rows(value, RowCountSource::Requests, name);
        let summed = op::elementwise("mtp.residual_add", &[endpoint(output.sublayer_output, "mtp.output_endpoints"), endpoint(output.residual, "mtp.residual_endpoints")],
            vec![self.hidden.clone()], DType::Bf16);
        linear("mtp.lm_head", op::rms_norm("mtp.head_norm", summed, self.head_norm, None), self.lm_head)
    }
}
