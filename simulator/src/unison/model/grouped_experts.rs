//! 一个 EP rank 上的专家子网：gate‖up → SiLU·mul → down，全部本地专家一次发射（grouped gemm），最后加权加回 token。
//! 负载（每个专家的比例、落到本 rank 的行数）由部署给，见 [`ExpertLoad`]。

use crate::timing::bridge::DType;
use crate::timing::Dim;
use crate::unison::dsl::{self, Tensor};
use crate::unison::op::{self, ExpertLoad};

/// 专家子网的 kernel 组合。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ExpertKernels {
    /// `grouped_gemm`，权重的 dtype 决定 backend。
    GroupedGemm,
    /// vLLM 的 fp8：逐专家量化激活，block-scale grouped gemm（输出 bf16），最后 `moe_finalize_routing` 加回 token。
    BlockScaleFp8,
}

/// 一个 EP rank 的专家权重。
pub struct Experts {
    /// 打包的 gate‖up：[本地专家数, 2·intermediate, hidden]。
    gate_up: Tensor,
    /// [本地专家数, hidden, intermediate]。
    down: Tensor,
    load: ExpertLoad,
    kernels: ExpertKernels,
    intermediate: Dim,
}

impl Experts {
    pub fn new(weight_prefix: &str, hidden: &Dim, intermediate: &Dim, dtype: DType, load: ExpertLoad, kernels: ExpertKernels) -> Self {
        let local_experts = Dim::param("local_experts", load.local_ppm.len() as u32);
        assert!(kernels == ExpertKernels::GroupedGemm || dtype == DType::Fp8E4m3, "block-scale 的专家 kernel 要求 fp8 权重");
        Experts {
            gate_up: dsl::parameter(&format!("{weight_prefix}.gate_up.weight"), vec![local_experts.clone(), 2 * intermediate.clone(), hidden.clone()], dtype),
            down: dsl::parameter(&format!("{weight_prefix}.down.weight"), vec![local_experts, hidden.clone(), intermediate.clone()], dtype),
            load,
            kernels,
            intermediate: intermediate.clone(),
        }
    }

    /// 返回按 (token, 专家) 行排的专家输出 [routed_rows, hidden]。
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

    /// 本 rank 的专家输出加权加回 token。
    pub fn finalize(&self, name: &str, expert_output: Tensor) -> Tensor {
        op::moe_finalize_routing(name, expert_output, &self.load)
    }
}
