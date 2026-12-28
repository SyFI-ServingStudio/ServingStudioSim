//! MiniMax-M4 routed MoE + shared expert as one NVFP4 MegaMoE EP section
//! (`MinimaxM4MegaMoeEpWorklet`).
//!
//! ```text
//! per rank  post_norm  the post-attention residual add + RMSNorm as one DeepInfer
//!                      launch (rms_norm_mxfp8: residual, BF16 rows for the gate,
//!                      MXFP8 rows, and the routed experts' NVFP4 operand, so no
//!                      separate quantization). The fused-shared side's form also
//!                      writes the shared expert's scales in MegaMoE's layout
//!                      (extra_sf_layout = mega_moe): post_norm_fused_shared.
//! per rank  gate       DeepGEMM BF16 mega gate: router GEMM (H -> experts),
//!                      scoring (sqrtsoftplus proxy for sigmoid) + bias, top-k,
//!                      slot map                                    (mega_gate)
//! group     mega_moe   NVFP4 W4A4 MegaMoE without the shared expert: NVLink EP
//!                      dispatch, SwiGLU routed experts, combine     (mega_moe)
//! per rank  shared_*   the MXFP8 shared expert as its own GEMMs: gate_up,
//!                      SiLU-and-mul, down
//! group     mega_moe_fused_shared
//!                      the one MegaMoE launch that also computes the MXFP8
//!                      shared expert                                (mega_moe)
//! ```
//!
//! Each call prices both sides, the fused-shared launch (with its norm form)
//! and the routed-only launch plus the separate shared expert (with its norm
//! form), and keeps the faster ([`fused_wins`]); the loser's leaves stay at
//! 0 ms. Which side wins moves with the step's rows, so neither form is a knob.
//!
//! Every EP rank enters the section with its own rows: under the TP arch the
//! residual shard (`cdiv(T, tp)`, no outer all-gather / reduce-scatter), under
//! the DP arch the rank's whole batch. The MegaMoE kernel synchronizes the EP
//! group, so the launch is priced on every rank's rows
//! ([`MegaMoeKernelInput::from_ranks`]: the busiest rank's rows and the group
//! total); the per-rank leaves (norm, gate, shared expert) are the busiest
//! rank's. MegaMoE runs clamped SwiGLU and its fused shared expert in its own
//! format; M4's plain SwiGLU is an epilogue difference inside the same launch
//! (proxy, same work shape).

use std::sync::Arc;

use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::expert_placement::SlotPlacement;
use crate::timing::kernels::mega_moe::profiled_ep_size;
use crate::timing::kernels::{
    MegaGateKernel, MegaGateKernelConfig, MegaGateKernelInput, MegaMoeKernel, MegaMoeKernelConfig,
    MegaMoeKernelInput, RmsNormMxfp8Kernel, RmsNormMxfp8KernelConfig, RmsNormMxfp8KernelInput,
    SiluAndMulKernel, SiluAndMulKernelConfig, SiluAndMulKernelInput, SingleGemmKernel,
    SingleGemmKernelConfig, SingleGemmKernelInput,
};
use crate::timing::result::Probe;
use crate::timing::{
    BuildError, CostNode, CostTreeBuilder, CoverageFlags, Evaluator, LeafMetrics, PerfApiBridge,
};
use crate::unison::op::compound::mega_moe_balanced::MegaMoeBalancedReference;
use crate::unison::op::compound::Op;

#[derive(Clone, Debug)]
pub struct MinimaxM4MegaMoeEpWorkletConfig {
    pub gpu_name: String,
    pub ep_size: u32,
    pub hidden_size: u32,
    pub moe_intermediate_size: u32,
    pub num_experts: u32,
    pub num_shared_experts: u32,
    pub top_k: u32,
    /// The scoring function the gate launch is priced with.
    pub scoring_func: String,
    pub max_tokens_per_rank: u32,
    /// The routed rows' source over the logical experts (the model's MoE
    /// layers folded into one demand).
    pub expert_demand: ExpertDemand,
    /// Where the `num_experts` logical experts sit on the group's slots;
    /// redundant (EPLB) slots add to the slots every rank holds.
    pub placement: SlotPlacement,
    pub gate_backends: Vec<&'static str>,
    /// NVFP4 MegaMoE backends of the routed-only launch.
    pub mega_moe_backends: Vec<&'static str>,
    /// The NVFP4 MegaMoE backend whose launch also computes the MXFP8 shared expert.
    pub fused_shared_backends: Vec<&'static str>,
    /// The separate shared expert's GEMMs (and their element format).
    pub shared_gemm_backends: Vec<&'static str>,
    pub shared_gemm_dtype: DType,
    pub act_backends: Vec<&'static str>,
    /// `rms_norm_mxfp8` with the NVFP4 routed copy.
    pub post_norm_backends: Vec<&'static str>,
}

#[derive(Clone, Debug)]
pub struct MinimaxM4MegaMoeEpWorkletResolved {
    pub ep_size: u32,
    pub post_norm: RmsNormMxfp8KernelConfig,
    pub gate: MegaGateKernelConfig,
    pub mega_moe: MegaMoeKernelConfig,
    /// gate_up GEMM, SiLU-and-mul, down GEMM of the separate shared expert.
    pub shared: (
        SingleGemmKernelConfig,
        SiluAndMulKernelConfig,
        SingleGemmKernelConfig,
    ),
    pub post_norm_fused: RmsNormMxfp8KernelConfig,
    pub mega_moe_fused: MegaMoeKernelConfig,
}

#[derive(Clone, Debug, Default)]
pub struct MinimaxM4MegaMoeEpWorkletInput {
    /// Rows each EP rank enters the section with (padding included).
    pub rank_tokens: Vec<u32>,
}

pub struct MinimaxM4MegaMoeEpWorklet {
    pub name: String,
    ep_size: u32,
    post_norm: Op<RmsNormMxfp8Kernel>,
    gate: Op<MegaGateKernel>,
    mega_moe: Op<MegaMoeKernel>,
    mega_moe_balanced: MegaMoeBalancedReference,
    shared: (
        Op<SingleGemmKernel>,
        Op<SiluAndMulKernel>,
        Op<SingleGemmKernel>,
    ),
    post_norm_fused: Op<RmsNormMxfp8Kernel>,
    mega_moe_fused: Op<MegaMoeKernel>,
    mega_moe_fused_balanced: MegaMoeBalancedReference,
}

impl MinimaxM4MegaMoeEpWorklet {
    pub fn resolve_config(
        cfg: &MinimaxM4MegaMoeEpWorkletConfig,
    ) -> MinimaxM4MegaMoeEpWorkletResolved {
        assert!(cfg.ep_size >= 1, "ep_size must be >= 1");
        assert!(
            cfg.num_shared_experts >= 1,
            "the M4 MoE layer has a shared expert"
        );
        // Physical slots: the logical experts plus any redundant (EPLB) copies.
        let slots = cfg.placement.num_slots(cfg.num_experts as usize) as u32;
        assert!(
            slots % cfg.ep_size == 0,
            "{slots} expert slots must divide by ep_size {}",
            cfg.ep_size
        );
        let gpu = cfg.gpu_name.clone();
        let shared_i = cfg.num_shared_experts * cfg.moe_intermediate_size;
        let gemm = |n: u32, k: u32| SingleGemmKernelConfig {
            backends: cfg.shared_gemm_backends.clone(),
            gpu_name: gpu.clone(),
            n: n.into(),
            k: k.into(),
            dtype: cfg.shared_gemm_dtype,
        };
        let norm = |mega_moe_sf: bool| RmsNormMxfp8KernelConfig {
            backends: cfg.post_norm_backends.clone(),
            gpu_name: gpu.clone(),
            hidden: cfg.hidden_size,
            return_bf16: true,
            residual: true,
            extra_sf_layout: mega_moe_sf.then(|| "mega_moe".to_string()),
            nvfp4_out: true,
            dtype: DType::Bf16,
            max_tokens_per_rank: cfg.max_tokens_per_rank,
        };
        let mega_moe = MegaMoeKernelConfig {
            backends: cfg.mega_moe_backends.clone(),
            gpu_name: gpu.clone(),
            ep_size: cfg.ep_size,
            hidden_size: cfg.hidden_size.into(),
            intermediate_size: cfg.moe_intermediate_size.into(),
            num_experts: slots,
            num_shared_experts: 0,
            top_k: cfg.top_k,
            activation_dtype: DType::Nvfp4E2m1,
            weight_dtype: DType::Nvfp4E2m1,
            // The fused-shared launch computes the shared expert on its MXFP8
            // path (the released shared expert is MXFP8).
            shared_dtype: DType::Mxfp8E4m3,
            max_tokens_per_rank: cfg.max_tokens_per_rank,
            profiled_ep_size: profiled_ep_size(cfg.ep_size),
            expert_demand: cfg.expert_demand.clone(),
            placement: cfg.placement,
            skew_demand: None,
        };
        MinimaxM4MegaMoeEpWorkletResolved {
            ep_size: cfg.ep_size,
            post_norm: norm(false),
            gate: MegaGateKernelConfig {
                backends: cfg.gate_backends.clone(),
                gpu_name: gpu.clone(),
                hidden_size: cfg.hidden_size.into(),
                num_experts: cfg.num_experts,
                num_physical_experts: slots,
                top_k: cfg.top_k,
                scoring_func: cfg.scoring_func.clone(),
                dtype: DType::Bf16,
                max_tokens_per_rank: cfg.max_tokens_per_rank,
            },
            shared: (
                gemm(2 * shared_i, cfg.hidden_size),
                SiluAndMulKernelConfig {
                    backends: cfg.act_backends.clone(),
                    gpu_name: gpu.clone(),
                    hidden_dim: shared_i.into(),
                    dtype: DType::Bf16,
                },
                gemm(cfg.hidden_size, shared_i),
            ),
            post_norm_fused: norm(true),
            mega_moe_fused: MegaMoeKernelConfig {
                backends: cfg.fused_shared_backends.clone(),
                num_shared_experts: cfg.num_shared_experts,
                ..mega_moe.clone()
            },
            mega_moe,
        }
    }

    pub fn build(
        name: String,
        r: MinimaxM4MegaMoeEpWorkletResolved,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        let mk = |slot: &str| format!("{name}.{slot}");
        fn op<K: Probe, C>(
            name: String,
            cfg: C,
            bridge: &PerfApiBridge,
            build: impl FnOnce(String, C, &PerfApiBridge) -> Result<K, BuildError>,
        ) -> Result<Op<K>, BuildError> {
            Ok(Op::new(name.clone(), Arc::new(build(name, cfg, bridge)?)))
        }
        let (gate_up, act, down) = r.shared;
        let mega_moe_balanced =
            MegaMoeBalancedReference::build(&mk("mega_moe"), [&r.mega_moe], bridge)?;
        let mega_moe_fused_balanced = MegaMoeBalancedReference::build(
            &mk("mega_moe_fused_shared"),
            [&r.mega_moe_fused],
            bridge,
        )?;
        Ok(Self {
            mega_moe_balanced,
            mega_moe_fused_balanced,
            ep_size: r.ep_size,
            post_norm: op(
                mk("post_norm"),
                r.post_norm,
                bridge,
                RmsNormMxfp8Kernel::build,
            )?,
            gate: op(mk("gate"), r.gate, bridge, MegaGateKernel::build)?,
            mega_moe: op(mk("mega_moe"), r.mega_moe, bridge, MegaMoeKernel::build)?,
            shared: (
                op(
                    mk("shared_gate_up"),
                    gate_up,
                    bridge,
                    SingleGemmKernel::build,
                )?,
                op(
                    mk("shared_silu_and_mul"),
                    act,
                    bridge,
                    SiluAndMulKernel::build,
                )?,
                op(mk("shared_down"), down, bridge, SingleGemmKernel::build)?,
            ),
            post_norm_fused: op(
                mk("post_norm_fused_shared"),
                r.post_norm_fused,
                bridge,
                RmsNormMxfp8Kernel::build,
            )?,
            mega_moe_fused: op(
                mk("mega_moe_fused_shared"),
                r.mega_moe_fused,
                bridge,
                MegaMoeKernel::build,
            )?,
            name,
        })
    }

    pub fn compile(&self, b: &mut CostTreeBuilder) -> CostNode {
        let (gate_up, act, down) = &self.shared;
        CostNode::Labeled {
            label: format!(
                "{} (MinimaxM4MegaMoeEpWorklet) [ep={}; NVFP4 mega_gate + mega_moe, \
                 shared expert best of fused / separate per call]",
                self.name, self.ep_size
            ),
            child: Box::new(CostNode::Sum(vec![
                self.post_norm.compile(b),
                self.gate.compile(b),
                self.mega_moe.compile(b),
                gate_up.compile(b),
                act.compile(b),
                down.compile(b),
                self.post_norm_fused.compile(b),
                self.mega_moe_fused.compile(b),
            ])),
        }
    }

    pub fn eval(&self, input: &MinimaxM4MegaMoeEpWorkletInput, ev: &mut Evaluator) {
        let m = input.rank_tokens.iter().copied().max().unwrap_or(0);
        let zero = m == 0;
        let group = MegaMoeKernelInput::from_ranks(input.rank_tokens.iter().copied());
        let eval =
            |kernel: &dyn Fn() -> LeafMetrics| if zero { LeafMetrics::ZERO } else { kernel() };
        let norm_in = RmsNormMxfp8KernelInput { num_tokens: m };
        let gate_in = MegaGateKernelInput { num_tokens: m };
        let gemm_in = SingleGemmKernelInput { m };
        let act_in = SiluAndMulKernelInput { num_tokens: m };
        let (gate_up, act, down) = &self.shared;
        let mut norm = eval(&|| self.post_norm.kernel.eval(&norm_in));
        let gate = eval(&|| self.gate.kernel.eval(&gate_in));
        // A routed call reports its time above the forced-balance reference
        // (routing_imbalance_ms); its own time is unchanged.
        let routed_call = |op: &Op<MegaMoeKernel>, balanced: &MegaMoeBalancedReference| {
            eval(&|| {
                let mut metrics = op.kernel.eval(&group);
                balanced.apply(&mut metrics, &group);
                metrics
            })
        };
        let mut routed = routed_call(&self.mega_moe, &self.mega_moe_balanced);
        let mut shared = [
            eval(&|| gate_up.kernel.eval(&gemm_in)),
            eval(&|| act.kernel.eval(&act_in)),
            eval(&|| down.kernel.eval(&gemm_in)),
        ];
        let mut fused_norm = eval(&|| self.post_norm_fused.kernel.eval(&norm_in));
        let mut fused = routed_call(&self.mega_moe_fused, &self.mega_moe_fused_balanced);
        if fused_wins(
            &[fused_norm, fused],
            &[norm, routed, shared[0], shared[1], shared[2]],
        ) {
            norm = LeafMetrics::ZERO;
            routed = LeafMetrics::ZERO;
            shared = [LeafMetrics::ZERO; 3];
        } else {
            fused_norm = LeafMetrics::ZERO;
            fused = LeafMetrics::ZERO;
        }
        ev.push(norm, || norm_in.clone().into());
        ev.push(gate, || gate_in.into());
        ev.push(routed, || group.clone().into());
        ev.push(shared[0], || gemm_in.clone().into());
        ev.push(shared[1], || act_in.into());
        ev.push(shared[2], || gemm_in.into());
        ev.push(fused_norm, || norm_in.into());
        ev.push(fused, || group.into());
    }
}

fn missing(m: &LeafMetrics) -> bool {
    m.coverage.contains(CoverageFlags::NO_COVERAGE)
}

/// The shared-fused side (its post_norm form + the shared-fused launch) beats
/// the separate side (its post_norm form + the routed-only launch + the shared
/// expert's three leaves) only when it has coverage and is strictly faster,
/// or the separate side lacks coverage. A missing side never wins on a 0-ms
/// price; with both missing the separate side is kept and its NO_COVERAGE
/// leaves abort.
fn fused_wins(fused: &[LeafMetrics], separate: &[LeafMetrics]) -> bool {
    let total = |side: &[LeafMetrics]| side.iter().map(|m| m.m.time_ms).sum::<f32>();
    !fused.iter().any(missing) && (separate.iter().any(missing) || total(fused) < total(separate))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timing::routing::RoutingDistribution;
    use crate::timing::Metrics4;

    fn leaf(time_ms: f32) -> LeafMetrics {
        LeafMetrics {
            m: Metrics4 {
                time_ms,
                ..LeafMetrics::ZERO.m
            },
            ..LeafMetrics::ZERO
        }
    }

    fn hole() -> LeafMetrics {
        LeafMetrics {
            coverage: CoverageFlags::NO_COVERAGE,
            ..LeafMetrics::ZERO
        }
    }

    fn cfg(ep: u32, placement: SlotPlacement) -> MinimaxM4MegaMoeEpWorkletConfig {
        MinimaxM4MegaMoeEpWorkletConfig {
            gpu_name: "NVIDIA B300".into(),
            ep_size: ep,
            hidden_size: 7168,
            moe_intermediate_size: 2048,
            num_experts: 384,
            num_shared_experts: 1,
            top_k: 4,
            scoring_func: "sqrtsoftplus".into(),
            max_tokens_per_rank: 8192,
            expert_demand: ExpertDemand::popularity(&RoutingDistribution::uniform(384), 2),
            placement,
            gate_backends: vec!["deepgemm_sm100"],
            mega_moe_backends: vec!["sgl_deepgemm_nvfp4"],
            fused_shared_backends: vec!["deepgemm_sm100_upstream_nvfp4_gs"],
            shared_gemm_backends: vec!["deepgemm_mxfp8"],
            shared_gemm_dtype: DType::Mxfp8E4m3,
            act_backends: vec!["vllm_cuda"],
            post_norm_backends: vec!["tilelang"],
        }
    }

    /// The two sides differ only where they should: the shared expert in the
    /// launch, and the norm writing MegaMoE's shared scales.
    #[test]
    fn the_two_sides_carry_their_own_launch_and_norm_form() {
        let r = MinimaxM4MegaMoeEpWorklet::resolve_config(&cfg(8, SlotPlacement::Contiguous));
        assert_eq!(
            (
                r.mega_moe.num_shared_experts,
                r.mega_moe_fused.num_shared_experts
            ),
            (0, 1)
        );
        assert_eq!(
            r.mega_moe_fused.backends,
            ["deepgemm_sm100_upstream_nvfp4_gs"]
        );
        assert_eq!(
            (r.mega_moe.activation_dtype, r.mega_moe.weight_dtype),
            (DType::Nvfp4E2m1, DType::Nvfp4E2m1)
        );
        assert_eq!(r.post_norm.extra_sf_layout, None);
        assert_eq!(
            r.post_norm_fused.extra_sf_layout.as_deref(),
            Some("mega_moe")
        );
        assert!(r.post_norm.nvfp4_out && r.post_norm.residual && r.post_norm.return_bf16);
        assert_eq!((r.shared.0.n.get(), r.shared.2.k.get()), (2 * 2048, 2048));
    }

    /// EPLB slots ride on every rank: 384 + 64 redundant over EP64 is 7 a
    /// rank; 384 + 32 = 416 slots do not split over 64 ranks.
    #[test]
    fn redundant_slots_must_split_over_the_ep_group() {
        let r = MinimaxM4MegaMoeEpWorklet::resolve_config(&cfg(
            64,
            SlotPlacement::Eplb { num_redundant: 64 },
        ));
        assert_eq!(
            (r.mega_moe.num_experts, r.gate.num_physical_experts),
            (448, 448)
        );
        let refused = std::panic::catch_unwind(|| {
            MinimaxM4MegaMoeEpWorklet::resolve_config(&cfg(
                64,
                SlotPlacement::Eplb { num_redundant: 32 },
            ))
        });
        assert!(refused.is_err(), "416 slots over EP64 must be refused");
    }

    /// The per-call choice keeps the side with the smaller total, each side
    /// with its own norm form.
    #[test]
    fn best_keeps_the_faster_side() {
        let sep =
            |norm: f32, routed: f32| [leaf(norm), leaf(routed), leaf(0.02), leaf(0.01), leaf(0.02)];
        assert!(fused_wins(&[leaf(0.003), leaf(0.12)], &sep(0.003, 0.10)));
        assert!(!fused_wins(&[leaf(0.003), leaf(0.12)], &sep(0.003, 0.06)));
        // A tie keeps the separate side.
        assert!(!fused_wins(&[leaf(0.003), leaf(0.15)], &sep(0.003, 0.10)));
        // A costlier fused-side norm (the MegaMoE scale copy) flips a near tie.
        assert!(!fused_wins(&[leaf(0.02), leaf(0.14)], &sep(0.003, 0.10)));
    }

    /// A side without coverage never wins on its 0-ms price.
    #[test]
    fn best_never_picks_a_missing_side() {
        let sep = [leaf(0.003), leaf(0.10), leaf(0.02), leaf(0.01), leaf(0.02)];
        assert!(!fused_wins(&[leaf(0.003), hole()], &sep));
        assert!(!fused_wins(&[hole(), leaf(0.01)], &sep));
        assert!(fused_wins(
            &[leaf(0.003), leaf(5.0)],
            &[leaf(0.003), hole(), leaf(0.02), leaf(0.01), leaf(0.02)]
        ));
        assert!(!fused_wins(
            &[leaf(0.003), hole()],
            &[leaf(0.003), hole(), leaf(0.02), leaf(0.01), leaf(0.02)]
        ));
    }
}
