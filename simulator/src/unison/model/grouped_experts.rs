//! The expert network on one EP rank: gate‖up → SiLU·mul → down, one launch for all local experts (grouped GEMM), then the weighted
//! sum back to tokens. The deployment gives the load (each expert's share and the rows routed to this rank), see [`ExpertLoad`].

use crate::timing::bridge::DType;
use crate::timing::Dim;
use crate::unison::dsl::{self, Tensor};
use crate::unison::op::{self, ExpertLoad};

/// Which kernels the expert network runs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ExpertKernels {
    /// `grouped_gemm`; the weight dtype decides the backend.
    GroupedGemm,
    /// vLLM's fp8: per-expert activation quantize, block-scale grouped GEMM (bf16 output), then `moe_finalize_routing` back to tokens.
    BlockScaleFp8,
}

/// Expert weights on one EP rank.
pub struct Experts {
    /// Packed gate‖up: [local experts, 2·intermediate, hidden].
    gate_up: Tensor,
    /// [local experts, hidden, intermediate].
    down: Tensor,
    load: ExpertLoad,
    kernels: ExpertKernels,
    intermediate: Dim,
}

impl Experts {
    pub fn new(weight_prefix: &str, hidden: &Dim, intermediate: &Dim, dtype: DType, load: ExpertLoad, kernels: ExpertKernels) -> Self {
        let local_experts = Dim::param("local_experts", load.local_ppm.len() as u32);
        assert!(kernels == ExpertKernels::GroupedGemm || dtype == DType::Fp8E4m3, "the block-scale expert kernels need fp8 weights");
        Experts {
            gate_up: dsl::parameter(&format!("{weight_prefix}.gate_up.weight"), vec![local_experts.clone(), 2 * intermediate.clone(), hidden.clone()], dtype),
            down: dsl::parameter(&format!("{weight_prefix}.down.weight"), vec![local_experts, hidden.clone(), intermediate.clone()], dtype),
            load,
            kernels,
            intermediate: intermediate.clone(),
        }
    }

    /// Returns the expert output [routed_rows, hidden], one row per (token, expert).
    pub fn forward(&self, prefix: &str, dispatched: Tensor) -> Tensor {
        let intermediate = self.intermediate.clone();
        match self.kernels {
            ExpertKernels::GroupedGemm => {
                let gate_up = op::grouped_gemm(&format!("{prefix}.gate_up"), dispatched, self.gate_up, &self.load);
                let activated = op::swiglu(&format!("{prefix}.activation"), gate_up, intermediate);
                op::grouped_gemm(&format!("{prefix}.down"), activated, self.down, &self.load)
            }
            ExpertKernels::BlockScaleFp8 => {
                let quantized = op::fp8_block_quant(&format!("{prefix}.gate_up.input_quant"), dispatched, &self.load);
                let gate_up = op::fp8_blockscale_grouped_gemm(&format!("{prefix}.gate_up.gemm"), quantized, self.gate_up, &self.load);
                let activated = op::swiglu(&format!("{prefix}.activation"), gate_up, intermediate);
                let quantized = op::fp8_block_quant(&format!("{prefix}.down.input_quant"), activated, &self.load);
                op::fp8_blockscale_grouped_gemm(&format!("{prefix}.down.gemm"), quantized, self.down, &self.load)
            }
        }
    }

    /// Weighted sum of this rank's expert output back to tokens.
    pub fn finalize(&self, name: &str, expert_output: Tensor) -> Tensor {
        op::moe_finalize_routing(name, expert_output, &self.load)
    }
}
