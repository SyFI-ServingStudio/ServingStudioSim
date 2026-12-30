//! Qwen4Exp (Qwen3.8-Flash-Next-NVFP4) on the vLLM fork, one GPU, with MTP speculative decoding. Modeled from the diverse_100 capture of
//! `nvidia/Qwen3.8-Flash-Next-NVFP4` at TP1 on B200 (Model Runner V2, breakable CUDA graphs, FULL_AND_PIECEWISE, MTP k = 3),
//! fork e1423a4d; the sparse attention and the draft passes follow vLLM v0.36.0. The expert kernel selects the experts itself, so a graph's padding rows go to experts too.
//!
//! Each layer is Gated DeltaNet ([`gdn`]) or sparse GQA ([`qsa`]) plus an MoE ([`moe`]); between sublayers there is a low-rank
//! hyper-connection over several residual streams ([`residual`]; one layer also adds an n-gram embedding). After the target model, the
//! same MTP layer runs once on every row of the batch, then draft tokens - 1 more times on each request's last row, unless no
//! request can use the step's drafts. The engine rules (padding, full-graph replay, which path a shortened verify takes) are in
//! [`batch`]: the iteration's batch is what QSA sees, and GDN and the later MTP passes each have a named batch.
//!
//! From a config to its forward: `arch.type` → the file of that name in [`archs`] → [`build`].

pub mod archs;
mod batch;
pub mod config;
mod gdn;
mod input_build;
mod model;
mod moe;
mod qsa;
mod residual;
#[cfg(test)]
mod mixer_tests;
#[cfg(test)]
mod tests;

pub use model::{build, UnisonQwen4ExpModel};

use kernel::bridge::DType;
use kernel::Dim;
use language::dsl::{self, AsyncStream, Tensor};

/// The second GPU stream, for work that overlaps the main one: the shared experts, or the beta and gate projection.
const AUX_STREAM: AsyncStream = AsyncStream::new("aux");
const ACTIVATION: DType = DType::Bf16;

/// Weight of a bf16 linear layer, [output width, input width].
fn linear_weight(name: &str, output_width: Dim, input_width: Dim) -> Tensor {
    dsl::parameter(&format!("{name}.weight"), vec![output_width, input_width], ACTIVATION)
}
