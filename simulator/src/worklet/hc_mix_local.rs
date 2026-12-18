//! One low-rank gated hyper-connection (HC) mix module on one GPU.
//!
//! The residual is `hc_count` streams of `hidden_size` (stream-outer). Each
//! module turns it into the next block's single-stream input (vLLM fork
//! `GatedResidual.mix` / `combine_and_mix`, `ops/hc.py`):
//!
//! 1. entry norm, one of
//!    - `hc_combine_norm`: the pending combine of the previous block's output
//!      fused with this module's per-stream Gemma RMSNorm (the usual case; the
//!      MTP layer's unit-injection combine launches the same kernel, and unit
//!      vs learned injection is within 3% above 1k rows, so no axis);
//!    - `grouped_rms_norm`: no combine is pending (the first module of the
//!      stack, and the module right after a standalone `hc_combine`, e.g. the
//!      one following a per-layer embedding addition);
//! 2. the down projection: merged low-rank down + injection GEMM, N =
//!    `hc_lowrank + hc_count` padded to 16 (`pad_size`), K = `hc_count *
//!    hidden_size`. A final mixer (`use_combine=False`) has no injection, so N
//!    = `hc_lowrank`;
//! 3. `scaled_silu` over the `hc_lowrank` columns;
//! 4. the up GEMM, N = `hc_count * hidden_size`, K = `hc_lowrank`;
//! 5. `hc_gate_mix`: the gated mean over the normalized streams.
//!
//! The GEMMs are BF16 `F.linear`. Plain `Sum`: every launch is on the main
//! stream and depends on the previous one.
//!
//! Small-M fusion (vLLM `GatedResidual._down_and_inject` / `_up_gate_mix`): at
//! decode widths steps 2-3 collapse into one CuTe-DSL launch, `hc_down_silu`
//! (a block module only; a final mixer's down projection stays a Linear plus
//! `scaled_silu`), and steps 4-5 into one, `hc_up_gate_mix`. A module is then
//! three launches: the entry norm, `hc_down_silu` and `hc_up_gate_mix`. The
//! unfused leaves stay in the tree and price the rows above the fused launches'
//! `fused_*_max_m`; the unused side is a zero slot (INV-1).

use crate::op::Op;
use crate::timing::bridge::DType;
use crate::timing::kernels::{
    GroupedRmsNormKernel, GroupedRmsNormKernelConfig, GroupedRmsNormKernelInput,
    HcCombineNormKernel, HcDownSiluKernel, HcFusedKernelConfig, HcFusedKernelInput,
    HcGateMixKernel, HcUpGateMixKernel, MhcRmsNormKernelConfig, MhcRmsNormKernelInput,
    ScaledSiluKernel, ScaledSiluKernelConfig, ScaledSiluKernelInput, SingleGemmKernel,
    SingleGemmKernelConfig, SingleGemmKernelInput,
};
use crate::timing::{BuildError, CostNode, CostTreeBuilder, Evaluator, PerfApiBridge};
use crate::worklet::glm53_common::{atomic, push_or_zero};

/// Row alignment the fork pads the merged down+inject projection to.
const DOWN_INJECT_ALIGN: u32 = 16;

/// What normalizes the residual streams at the module's entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HcMixEntry {
    /// A combine is pending: `hc_combine_norm`.
    CombineNorm,
    /// No combine is pending: `grouped_rms_norm`.
    GroupedNorm,
}

#[derive(Clone, Debug)]
pub struct HcMixLocalWorkletConfig {
    pub hidden_size: u32,
    pub hc_count: u32,
    pub hc_lowrank: u32,
    pub entry: HcMixEntry,
    /// `true` for a block module (the down GEMM also emits the next combine's
    /// injection); `false` for a final mixer.
    pub use_combine: bool,
    pub dtype: DType,
    pub gpu_name: String,
    /// The HC Triton kernels (norms, `scaled_silu`, `hc_gate_mix`).
    pub hc_backends: Vec<&'static str>,
    pub gemm_backends: Vec<&'static str>,
    /// The fused CuTe-DSL launches (`hc_down_silu`, `hc_up_gate_mix`); empty
    /// prices every module unfused (the shape or GPU is not eligible).
    pub fused_backends: Vec<&'static str>,
    /// Rows up to which the fused down launch is taken.
    pub fused_down_max_m: u32,
    /// Rows up to which the fused up launch is taken.
    pub fused_up_max_m: u32,
}

#[derive(Clone, Debug)]
pub struct HcMixLocalWorkletResolved {
    pub raw_cfg: HcMixLocalWorkletConfig,
    pub combine_norm: Option<MhcRmsNormKernelConfig>,
    pub grouped_norm: Option<GroupedRmsNormKernelConfig>,
    pub down: SingleGemmKernelConfig,
    pub silu: ScaledSiluKernelConfig,
    pub up: SingleGemmKernelConfig,
    pub gate_mix: MhcRmsNormKernelConfig,
    /// `Some` for a block module with fused backends.
    pub fused_down: Option<HcFusedKernelConfig>,
    pub fused_up: Option<HcFusedKernelConfig>,
}

#[derive(Clone, Debug, Default)]
pub struct HcMixLocalWorkletInput {
    pub num_tokens: u32,
}

pub struct HcMixLocalWorklet {
    pub name: String,
    combine_norm: Option<Op<HcCombineNormKernel>>,
    grouped_norm: Option<Op<GroupedRmsNormKernel>>,
    down: Op<SingleGemmKernel>,
    silu: Op<ScaledSiluKernel>,
    up: Op<SingleGemmKernel>,
    gate_mix: Op<HcGateMixKernel>,
    fused_down: Option<Op<HcDownSiluKernel>>,
    fused_up: Option<Op<HcUpGateMixKernel>>,
    resolved: HcMixLocalWorkletResolved,
}

/// Output columns of the down projection.
pub fn down_proj_width(hc_lowrank: u32, hc_count: u32, use_combine: bool) -> u32 {
    if use_combine {
        (hc_lowrank + hc_count).next_multiple_of(DOWN_INJECT_ALIGN)
    } else {
        hc_lowrank
    }
}

impl HcMixLocalWorklet {
    pub fn resolve_config(cfg: &HcMixLocalWorkletConfig) -> HcMixLocalWorkletResolved {
        assert!(
            cfg.hidden_size > 0 && cfg.hc_count > 0 && cfg.hc_lowrank > 0,
            "HC mix needs positive hidden_size, hc_count and hc_lowrank"
        );
        let streams = cfg.hidden_size * cfg.hc_count;
        let multi_stream = || MhcRmsNormKernelConfig {
            backends: cfg.hc_backends.clone(),
            gpu_name: cfg.gpu_name.clone(),
            hidden_size: cfg.hidden_size.into(),
            hc_mult: cfg.hc_count,
            hidden_dtype: cfg.dtype,
        };
        let gemm = |n: u32, k: u32| SingleGemmKernelConfig {
            backends: cfg.gemm_backends.clone(),
            gpu_name: cfg.gpu_name.clone(),
            n: n.into(),
            k: k.into(),
            dtype: cfg.dtype,
        };
        let fused = || HcFusedKernelConfig {
            backends: cfg.fused_backends.clone(),
            gpu_name: cfg.gpu_name.clone(),
            hidden_size: cfg.hidden_size.into(),
            hc_mult: cfg.hc_count,
            hc_lowrank: cfg.hc_lowrank,
            hidden_dtype: cfg.dtype,
        };
        let fusable = !cfg.fused_backends.is_empty();
        HcMixLocalWorkletResolved {
            fused_down: (fusable && cfg.use_combine).then(fused),
            fused_up: fusable.then(fused),
            combine_norm: (cfg.entry == HcMixEntry::CombineNorm).then(multi_stream),
            grouped_norm: (cfg.entry == HcMixEntry::GroupedNorm).then(|| {
                GroupedRmsNormKernelConfig {
                    backends: cfg.hc_backends.clone(),
                    gpu_name: cfg.gpu_name.clone(),
                    hidden_size: cfg.hidden_size.into(),
                    num_groups: cfg.hc_count,
                    hidden_dtype: cfg.dtype,
                }
            }),
            down: gemm(
                down_proj_width(cfg.hc_lowrank, cfg.hc_count, cfg.use_combine),
                streams,
            ),
            silu: ScaledSiluKernelConfig {
                backends: cfg.hc_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                width: cfg.hc_lowrank.into(),
                hidden_dtype: cfg.dtype,
            },
            up: gemm(streams, cfg.hc_lowrank),
            gate_mix: multi_stream(),
            raw_cfg: cfg.clone(),
        }
    }

    pub fn build(
        name: String,
        resolved: HcMixLocalWorkletResolved,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        let combine_norm = resolved
            .combine_norm
            .clone()
            .map(|c| atomic(&name, "combine_norm", c, HcCombineNormKernel::build, bridge))
            .transpose()?;
        let grouped_norm = resolved
            .grouped_norm
            .clone()
            .map(|c| {
                atomic(
                    &name,
                    "grouped_norm",
                    c,
                    GroupedRmsNormKernel::build,
                    bridge,
                )
            })
            .transpose()?;
        let fused_down = resolved
            .fused_down
            .clone()
            .map(|c| atomic(&name, "fused_down", c, HcDownSiluKernel::build, bridge))
            .transpose()?;
        let fused_up = resolved
            .fused_up
            .clone()
            .map(|c| atomic(&name, "fused_up", c, HcUpGateMixKernel::build, bridge))
            .transpose()?;
        Ok(Self {
            fused_down,
            fused_up,
            combine_norm,
            grouped_norm,
            down: atomic(
                &name,
                "down",
                resolved.down.clone(),
                SingleGemmKernel::build,
                bridge,
            )?,
            silu: atomic(
                &name,
                "silu",
                resolved.silu.clone(),
                ScaledSiluKernel::build,
                bridge,
            )?,
            up: atomic(
                &name,
                "up",
                resolved.up.clone(),
                SingleGemmKernel::build,
                bridge,
            )?,
            gate_mix: atomic(
                &name,
                "gate_mix",
                resolved.gate_mix.clone(),
                HcGateMixKernel::build,
                bridge,
            )?,
            name,
            resolved,
        })
    }

    pub fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        let mut children = Vec::with_capacity(7);
        if let Some(op) = &self.combine_norm {
            children.push(op.compile(builder));
        }
        if let Some(op) = &self.grouped_norm {
            children.push(op.compile(builder));
        }
        children.push(self.down.compile(builder));
        children.push(self.silu.compile(builder));
        children.push(self.up.compile(builder));
        children.push(self.gate_mix.compile(builder));
        if let Some(op) = &self.fused_down {
            children.push(op.compile(builder));
        }
        if let Some(op) = &self.fused_up {
            children.push(op.compile(builder));
        }
        let cfg = &self.resolved.raw_cfg;
        CostNode::Labeled {
            label: format!(
                "{} (HcMixLocalWorklet) [local; entry={:?}; streams={}x{}; lowrank={}; down_n={}]",
                self.name,
                cfg.entry,
                cfg.hc_count,
                cfg.hidden_size,
                cfg.hc_lowrank,
                self.resolved.down.n.get(),
            ),
            child: Box::new(CostNode::Sum(children)),
        }
    }

    pub fn eval(&self, input: &HcMixLocalWorkletInput, ev: &mut Evaluator) {
        let m = input.num_tokens;
        let zero = m == 0;
        if let Some(op) = &self.combine_norm {
            push_or_zero(op, MhcRmsNormKernelInput { num_tokens: m }, zero, ev);
        }
        if let Some(op) = &self.grouped_norm {
            push_or_zero(op, GroupedRmsNormKernelInput { num_tokens: m }, zero, ev);
        }
        let cfg = &self.resolved.raw_cfg;
        let down_fused = self.fused_down.is_some() && m <= cfg.fused_down_max_m;
        let up_fused = self.fused_up.is_some() && m <= cfg.fused_up_max_m;
        // A final mixer's down projection is never fused, so it keeps its SiLU.
        push_or_zero(&self.down, SingleGemmKernelInput { m }, zero || down_fused, ev);
        push_or_zero(
            &self.silu,
            ScaledSiluKernelInput { num_tokens: m },
            zero || down_fused,
            ev,
        );
        push_or_zero(&self.up, SingleGemmKernelInput { m }, zero || up_fused, ev);
        push_or_zero(
            &self.gate_mix,
            MhcRmsNormKernelInput { num_tokens: m },
            zero || up_fused,
            ev,
        );
        if let Some(op) = &self.fused_down {
            push_or_zero(op, HcFusedKernelInput { num_tokens: m }, zero || !down_fused, ev);
        }
        if let Some(op) = &self.fused_up {
            push_or_zero(op, HcFusedKernelInput { num_tokens: m }, zero || !up_fused, ev);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(entry: HcMixEntry, use_combine: bool) -> HcMixLocalWorkletConfig {
        HcMixLocalWorkletConfig {
            hidden_size: 2560,
            hc_count: 4,
            hc_lowrank: 320,
            entry,
            use_combine,
            dtype: DType::Bf16,
            gpu_name: "NVIDIA B200".into(),
            hc_backends: vec!["vllm_triton"],
            gemm_backends: vec!["torch_linear_vllm"],
            fused_backends: Vec::new(),
            fused_down_max_m: 48,
            fused_up_max_m: 32,
        }
    }

    fn fused_cfg(entry: HcMixEntry, use_combine: bool) -> HcMixLocalWorkletConfig {
        HcMixLocalWorkletConfig {
            fused_backends: vec!["vllm_cute_dsl"],
            ..cfg(entry, use_combine)
        }
    }

    /// The merged down+inject GEMM pads lowrank + hc_count to 16 rows; a final
    /// mixer has no injection and no pad. Both match the profiled rows.
    #[test]
    fn down_width_pads_the_injection_and_final_mixer_drops_it() {
        let block = HcMixLocalWorklet::resolve_config(&cfg(HcMixEntry::CombineNorm, true));
        assert_eq!((block.down.n.get(), block.down.k.get()), (336, 10240));
        assert_eq!((block.up.n.get(), block.up.k.get()), (10240, 320));
        assert_eq!(block.silu.width.get(), 320);
        let last = HcMixLocalWorklet::resolve_config(&cfg(HcMixEntry::CombineNorm, false));
        assert_eq!(last.down.n.get(), 320);
        assert_eq!(down_proj_width(320, 4, true), 336);
        assert_eq!(down_proj_width(12, 4, true), 16);
    }

    /// Exactly one entry norm exists, chosen by whether a combine is pending.
    #[test]
    fn entry_selects_exactly_one_norm_leaf() {
        let bridge = PerfApiBridge::new_uninit_for_test();
        bridge.enable_enumerate();
        for (entry, combine, grouped) in [
            (HcMixEntry::CombineNorm, true, false),
            (HcMixEntry::GroupedNorm, false, true),
        ] {
            let w = HcMixLocalWorklet::build(
                "hc".into(),
                HcMixLocalWorklet::resolve_config(&cfg(entry, true)),
                &bridge,
            )
            .unwrap();
            assert_eq!(w.combine_norm.is_some(), combine);
            assert_eq!(w.grouped_norm.is_some(), grouped);
            let mut b = CostTreeBuilder::new();
            let root = w.compile(&mut b);
            assert_eq!(b.finish(root).n_slots(), 5);
        }
    }

    /// Fused backends add the two fused launches; a final mixer has no fused
    /// down projection (no injection, its Linear + SiLU stay).
    #[test]
    fn fused_backends_add_the_fused_leaves_to_a_block_module_only() {
        let bridge = PerfApiBridge::new_uninit_for_test();
        bridge.enable_enumerate();
        for (use_combine, slots, down) in [(true, 7, true), (false, 6, false)] {
            let w = HcMixLocalWorklet::build(
                "hc".into(),
                HcMixLocalWorklet::resolve_config(&fused_cfg(HcMixEntry::CombineNorm, use_combine)),
                &bridge,
            )
            .unwrap();
            assert_eq!(w.fused_down.is_some(), down);
            assert!(w.fused_up.is_some());
            let mut b = CostTreeBuilder::new();
            let root = w.compile(&mut b);
            assert_eq!(b.finish(root).n_slots(), slots);
        }
    }
}
