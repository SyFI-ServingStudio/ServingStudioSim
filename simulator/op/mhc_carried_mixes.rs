//! mHC where a sub-layer takes its pre mixes from the sub-layer before it → L1 `mhc_mix_stats_sinkhorn`, `mhc_combine_rms_norm`,
//! `mhc_post_combine_rms_norm`.
//!
//! The next input needs only the mixes the last mix call wrote, so the mixes are a call of their own that can run beside the sub-layer.
//! [`mhc`](crate::mhc) has the kernels that compute the mixes from the streams they then combine, and [`mhc_post`](crate::mhc_post), which
//! both forms use.

use kernel::bridge::DType;
use kernel::kernels::{
    MhcCombineRmsNormKernelConfig, MhcCombineRmsNormSpec, MhcMixStatsSinkhornKernelConfig, MhcMixStatsSinkhornSpec, MhcPostCombineRmsNormSpec, MhcRmsNormKernelInput,
};
use kernel::Dim;
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, Extent, NewOutput, Stash, Tensor};
use crate::{MhcMix, OperandNames, SingleKernelOp};

/// The fp32 weights of one mix call.
#[derive(Clone, Copy, Debug)]
pub struct MhcMixWeights {
    /// [hc·(2 + hc), hc·hidden].
    pub projection: Tensor,
    /// [3].
    pub scale: Tensor,
    /// [hc·(2 + hc)].
    pub base: Tensor,
}

impl MhcMixWeights {
    /// Declares `{prefix}_{fn,scale,base}`.
    pub fn declare(prefix: &str, hc_mult: &Dim, hidden: &Dim) -> Self {
        let mix_width = hc_mult.clone() * (hc_mult.clone() + 2);
        MhcMixWeights {
            projection: dsl::parameter(&format!("{prefix}_fn"), vec![mix_width.clone(), hc_mult.clone() * hidden.clone()], DType::Fp32),
            scale: dsl::parameter(&format!("{prefix}_scale"), vec![Dim::lit(3)], DType::Fp32),
            base: dsl::parameter(&format!("{prefix}_base"), vec![mix_width], DType::Fp32),
        }
    }
}

/// What one mix call writes: `pre` [rows, hc] for the next input, and the coefficients of this sub-layer's post.
#[derive(Clone, Copy, Debug, Stash)]
pub struct MhcCarriedMixes {
    pub pre: Tensor,
    pub post: MhcMix,
}

/// Mixes from the streams [rows, hc, hidden]: projection, then Sinkhorn → L1 `mhc_mix_stats_sinkhorn`. `max_rows`, here and below, is the
/// most rows this deployment gives the call.
pub fn mhc_mix_stats_sinkhorn(name: &str, residual_stream: Tensor, weights: &MhcMixWeights, sinkhorn_iterations: u32, max_rows: u32) -> MhcCarriedMixes {
    let info = dsl::tensor_info(residual_stream);
    let (hc_mult, hidden) = streams(name, residual_stream);
    let description = MixStatsSinkhorn {
        config: MhcMixStatsSinkhornKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            hidden_size: hidden,
            hc_mult: hc_mult.get(),
            hidden_dtype: info.dtype,
            sinkhorn_iters: sinkhorn_iterations,
            max_tokens_per_rank: max_rows,
        },
        row_count_source: info.row_count_source(),
    };
    let output = |local: &str, row: Vec<Dim>| NewOutput {
        name: format!("{name}.{local}"),
        shape: [info.shape[0].clone()].into_iter().chain(row.into_iter().map(Extent::Fixed)).collect(),
        dtype: DType::Fp32,
    };
    let outputs = vec![output("pre_mix", vec![hc_mult.clone()]), output("post_mix", vec![hc_mult.clone(), Dim::lit(1)]), output("comb_mix", vec![hc_mult.clone(), hc_mult])];
    let written = dsl::record_op(name, Box::new(description), vec![residual_stream, weights.projection, weights.scale, weights.base], outputs, vec![]);
    MhcCarriedMixes { pre: written[0], post: MhcMix { post: written[1], comb: written[2] } }
}

/// The next input [rows, hidden]: the streams summed with `pre`, then RMSNorm → L1 `mhc_combine_rms_norm`.
pub fn mhc_combine_rms_norm(name: &str, residual_stream: Tensor, pre: Tensor, norm: Tensor, max_rows: u32) -> Tensor {
    let description = CombineRmsNorm { config: combine_config(name, residual_stream, max_rows), row_count_source: dsl::tensor_info(residual_stream).row_count_source() };
    let output = sublayer_input(name, residual_stream);
    dsl::record_op(name, Box::new(description), vec![residual_stream, pre, norm], vec![output], vec![])[0]
}

/// The seam between two sub-layers in one call: `sublayer_output` into the streams, then [`mhc_combine_rms_norm`] of the new streams → L1
/// `mhc_post_combine_rms_norm`. Returns (new streams, next input).
pub fn mhc_post_combine_rms_norm(name: &str, sublayer_output: Tensor, residual_stream: Tensor, mixes: MhcCarriedMixes, norm: Tensor, max_rows: u32) -> (Tensor, Tensor) {
    let info = dsl::tensor_info(residual_stream);
    dsl::expect_shape(name, sublayer_output, &[info.shape[0].clone(), info.shape[2].clone()]);
    let description = PostCombineRmsNorm { config: combine_config(name, residual_stream, max_rows), row_count_source: info.row_count_source() };
    let outputs = vec![NewOutput { name: format!("{name}.residual_stream"), shape: info.shape.clone(), dtype: info.dtype }, sublayer_input(name, residual_stream)];
    let written = dsl::record_op(name, Box::new(description), vec![sublayer_output, residual_stream, mixes.pre, mixes.post.post, mixes.post.comb, norm], outputs, vec![]);
    (written[0], written[1])
}

/// (hc_mult, hidden) of streams [rows, hc_mult, hidden].
fn streams(name: &str, residual_stream: Tensor) -> (Dim, Dim) {
    let info = dsl::tensor_info(residual_stream);
    let [_, hc_mult, hidden] = info.shape.as_slice() else { panic!("{name}: {} must be [rows, hc_mult, hidden]", info.name) };
    (hc_mult.fixed().clone(), hidden.fixed().clone())
}

fn sublayer_input(name: &str, residual_stream: Tensor) -> NewOutput {
    let info = dsl::tensor_info(residual_stream);
    NewOutput { name: format!("{name}.output"), shape: vec![info.shape[0].clone(), info.shape[2].clone()], dtype: info.dtype }
}

fn combine_config(name: &str, residual_stream: Tensor, max_rows: u32) -> MhcCombineRmsNormKernelConfig {
    let (hc_mult, hidden) = streams(name, residual_stream);
    MhcCombineRmsNormKernelConfig {
        backends: Vec::new(),
        gpu_name: dsl::gpu_name(),
        hidden_size: hidden,
        hc_mult: hc_mult.get(),
        hidden_dtype: residual_stream.dtype(),
        max_tokens_per_rank: max_rows,
    }
}

#[derive(Clone, Debug)]
struct MixStatsSinkhorn {
    config: MhcMixStatsSinkhornKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for MixStatsSinkhorn {
    type Spec = MhcMixStatsSinkhornSpec;

    fn config(&self) -> &MhcMixStatsSinkhornKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> MhcRmsNormKernelInput {
        MhcRmsNormKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["residual_stream", "fn", "scale", "base"], writes: &["pre_mix", "post_mix", "comb_mix"] }
    }
}

#[derive(Clone, Debug)]
struct CombineRmsNorm {
    config: MhcCombineRmsNormKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for CombineRmsNorm {
    type Spec = MhcCombineRmsNormSpec;

    fn config(&self) -> &MhcCombineRmsNormKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> MhcRmsNormKernelInput {
        MhcRmsNormKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["residual_stream", "pre_mix", "norm"], writes: &["output"] }
    }
}

#[derive(Clone, Debug)]
struct PostCombineRmsNorm {
    config: MhcCombineRmsNormKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for PostCombineRmsNorm {
    type Spec = MhcPostCombineRmsNormSpec;

    fn config(&self) -> &MhcCombineRmsNormKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> MhcRmsNormKernelInput {
        MhcRmsNormKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["sublayer_output", "residual_stream", "pre_mix", "post_mix", "comb_mix", "norm"], writes: &["residual_stream", "output"] }
    }
}
