//! BF16 sibling of [`super::vllm_fp8_moe_shared_stream_local`]: the same
//! router, aux-stream shared expert and add, around a TRT-LLM BF16 routed MoE
//! (a checkpoint whose MTP experts are left unquantized next to NVFP4 target
//! layers, e.g. Qwen4-35B-A3B).
//!
//! The routed callable is [`Bf16MoeLocalWorklet`]: vLLM's unquantized MoE
//! oracle picks FlashInfer TRT-LLM first on SM100 (`oracle/unquantized.py`),
//! whose `trtllm_bf16_moe` routes in-kernel from BF16 logits. BF16 activations
//! reach it directly, so there is no input quant and no scale transpose.

use crate::op::Op;
use crate::timing::bridge::DType;
use crate::timing::kernels::{
    ElementwiseKernel, ElementwiseKernelConfig, SingleGemmKernel, SingleGemmKernelConfig,
    SingleGemmKernelInput,
};
use crate::timing::{BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, PerfApiBridge};

use super::bf16_gated_shared_expert_local::{
    Bf16GatedSharedExpertLocalWorklet, Bf16GatedSharedExpertLocalWorkletConfig,
    Bf16GatedSharedExpertLocalWorkletResolved,
};
use super::bf16_moe_local::{
    Bf16MoeLocalWorklet, Bf16MoeLocalWorkletConfig, Bf16MoeLocalWorkletInput,
    Bf16MoeLocalWorkletResolved,
};
use super::deepseek_v41_common::SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD;
use super::glm53_common::{atomic, push_or_zero};
use super::vllm_nvfp4_moe_shared_stream_local::{
    add_config, build_shared_pair, compose_block, eval_shared_and_add, resolve_shared, router_gemm,
};

#[derive(Clone, Debug)]
pub struct VllmBf16MoeSharedStreamLocalWorkletConfig {
    pub hidden: Dim,
    pub num_experts: Dim,
    pub activation_dtype: DType,
    pub gpu_name: String,
    pub router_backends: Vec<&'static str>,
    pub add_backends: Vec<&'static str>,
    pub shared: Bf16GatedSharedExpertLocalWorkletConfig,
    /// See the NVFP4 block: the gate and add are inside the next combine.
    pub shared_gate_add_in_combine: bool,
    /// BF16 routed experts; `expert_demand` as in the NVFP4 block.
    pub routed: Bf16MoeLocalWorkletConfig,
}

#[derive(Clone, Debug)]
pub struct VllmBf16MoeSharedStreamLocalWorkletResolved {
    pub raw_cfg: VllmBf16MoeSharedStreamLocalWorkletConfig,
    pub router: SingleGemmKernelConfig,
    pub routed: Bf16MoeLocalWorkletResolved,
    pub shared: Bf16GatedSharedExpertLocalWorkletResolved,
    pub add: ElementwiseKernelConfig,
}

pub struct VllmBf16MoeSharedStreamLocalWorklet {
    pub name: String,
    pub router: Op<SingleGemmKernel>,
    pub routed: Bf16MoeLocalWorklet,
    pub shared: Bf16GatedSharedExpertLocalWorklet,
    pub shared_serial: Bf16GatedSharedExpertLocalWorklet,
    pub add: Op<ElementwiseKernel>,
    resolved: VllmBf16MoeSharedStreamLocalWorkletResolved,
}

impl VllmBf16MoeSharedStreamLocalWorklet {
    pub fn resolve_config(
        cfg: &VllmBf16MoeSharedStreamLocalWorkletConfig,
    ) -> VllmBf16MoeSharedStreamLocalWorkletResolved {
        assert_eq!(
            cfg.routed.hidden.get(),
            cfg.hidden.get(),
            "routed hidden must match the block"
        );
        assert_eq!(
            cfg.routed.num_experts.get(),
            cfg.num_experts.get(),
            "routed num_experts must match the router"
        );
        assert_eq!(
            (cfg.routed.ep_size, cfg.routed.tp_size),
            (1, 1),
            "a local block holds every expert whole"
        );
        VllmBf16MoeSharedStreamLocalWorkletResolved {
            router: router_gemm(
                &cfg.router_backends,
                &cfg.gpu_name,
                cfg.hidden.clone(),
                cfg.num_experts.clone(),
                cfg.activation_dtype,
            ),
            routed: Bf16MoeLocalWorklet::resolve_config(&cfg.routed),
            shared: resolve_shared(&cfg.shared, &cfg.hidden),
            add: add_config(
                &cfg.add_backends,
                &cfg.gpu_name,
                &cfg.hidden,
                cfg.activation_dtype,
            ),
            raw_cfg: cfg.clone(),
        }
    }

    pub fn build(
        name: String,
        resolved: VllmBf16MoeSharedStreamLocalWorkletResolved,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        let r = resolved.clone();
        let n = name.as_str();
        let (shared, shared_serial) = build_shared_pair(n, &r.shared, bridge)?;
        Ok(Self {
            router: atomic(n, "router", r.router, SingleGemmKernel::build, bridge)?,
            routed: Bf16MoeLocalWorklet::build(format!("{n}.routed"), r.routed, bridge)?,
            shared,
            shared_serial,
            add: atomic(
                n,
                "shared_routed_add",
                r.add,
                ElementwiseKernel::build,
                bridge,
            )?,
            name,
            resolved,
        })
    }

    pub fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        let routed_branch = vec![self.router.compile(builder), self.routed.compile(builder)];
        let cfg = &self.resolved.raw_cfg;
        compose_block(
            format!(
                "{} (VllmBf16MoeSharedStreamLocalWorklet) [local (1 GPU); BF16 routed, {} \
                 experts top-{}; BF16 shared on aux stream at <= {} rows]",
                self.name, cfg.num_experts, cfg.routed.top_k, SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD
            ),
            routed_branch,
            &self.shared,
            &self.shared_serial,
            &self.add,
            builder,
        )
    }

    pub fn eval(&self, num_tokens: u32, ev: &mut Evaluator) {
        let zero = num_tokens == 0;
        push_or_zero(&self.router, SingleGemmKernelInput { m: num_tokens }, zero, ev);
        self.routed
            .eval_or_zero(&Bf16MoeLocalWorkletInput { num_tokens }, zero, ev);
        eval_shared_and_add(
            num_tokens,
            self.resolved.raw_cfg.shared_gate_add_in_combine,
            &self.shared,
            &self.shared_serial,
            &self.add,
            ev,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timing::cache::interp::CoverageFlags;
    use crate::timing::expert_demand::ExpertDemand;
    use crate::timing::routing::RoutingDistribution;
    use crate::timing::{LeafMetrics, SlotInput};

    use super::super::bf16_gated_shared_expert_local::tests::cfg as shared_cfg;

    fn cfg() -> VllmBf16MoeSharedStreamLocalWorkletConfig {
        VllmBf16MoeSharedStreamLocalWorkletConfig {
            hidden: 2560.into(),
            num_experts: 512.into(),
            activation_dtype: DType::Bf16,
            gpu_name: "NVIDIA B200".into(),
            router_backends: vec!["torch_linear_vllm"],
            add_backends: vec!["torch"],
            shared: shared_cfg(),
            shared_gate_add_in_combine: false,
            routed: Bf16MoeLocalWorkletConfig {
                hidden: 2560.into(),
                moe_intermediate: 640.into(),
                num_experts: 512.into(),
                ep_size: 1,
                tp_size: 1,
                top_k: 10,
                dtype: DType::Bf16,
                gpu_name: "NVIDIA B200".into(),
                moe_backends: vec!["flashinfer_trtllm_sm100"],
                routing_method: "renormalize_naive".into(),
                n_group: 0,
                topk_group: 0,
                routed_scaling_numerator: 1,
                routed_scaling_denominator: 1,
                expert_demand: ExpertDemand::popularity(&RoutingDistribution::uniform(512), 1),
                folded_rank_position: 0,
            },
        }
    }

    fn enumerate_worklet() -> VllmBf16MoeSharedStreamLocalWorklet {
        let bridge = PerfApiBridge::new_uninit_for_test();
        bridge.enable_enumerate();
        VllmBf16MoeSharedStreamLocalWorklet::build(
            "mtp.mlp".into(),
            VllmBf16MoeSharedStreamLocalWorklet::resolve_config(&cfg()),
            &bridge,
        )
        .unwrap()
    }

    #[test]
    fn the_routed_branch_is_router_plus_one_bf16_callable() {
        let worklet = enumerate_worklet();
        let mut builder = CostTreeBuilder::new();
        let root = worklet.compile(&mut builder);
        let tree = builder.finish(root);
        let names: Vec<_> = tree
            .slots
            .iter()
            .map(|slot| slot.name.strip_prefix("mtp.mlp.").unwrap().to_string())
            .collect();
        assert_eq!(&names[..2], ["router", "routed.fused_moe"]);
        assert_eq!(names.last().unwrap(), "shared_routed_add");
        assert_eq!(tree.n_slots(), 2 + 6 + 6 + 1);
    }

    #[test]
    fn an_empty_call_fills_every_slot_with_zeros() {
        let worklet = enumerate_worklet();
        let mut builder = CostTreeBuilder::new();
        let root = worklet.compile(&mut builder);
        let tree = builder.finish(root);
        let mut metrics = vec![LeafMetrics::MISS; tree.n_slots()];
        let mut inputs: Vec<SlotInput> = Vec::new();
        let mut ev = Evaluator::with_inputs(&mut metrics, &mut inputs);
        worklet.eval(0, &mut ev);
        assert_eq!(ev.filled(), tree.n_slots());
        assert!(metrics.iter().all(|m| m.coverage == CoverageFlags::EMPTY));
    }
}
