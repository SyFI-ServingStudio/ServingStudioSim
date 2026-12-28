//! GLM-5.2 local dense-FFN worklet in **vLLM kernel granularity**.
//!
//! Same section as [`super::glm52_dense_ffn_local`]: post-attention residual
//! RMSNorm -> fused gate/up projection -> SiLU-and-multiply -> down projection.
//!
//! The one divergence: vLLM launches a BF16->FP8 block quantisation
//! (`fp8_blockscale_gemm::scale_1x128_kernel`) before **each** dense FP8 GEMM,
//! so this worklet cuts those as explicit leaves. Measured: 3 dense layers x 2
//! = 6 launches/iteration (`doc/alignment/glm52_dp8_ep8_report.md` section 4.3
//! decodes all 411 unmodelled quant launches by GEMM shape; these two are
//! (24576, 6144) and (6144, 12288)).
//!
//! The quant leaves exist only when `gemm_dtype` is FP8.

use std::sync::Arc;

use crate::timing::bridge::DType;
use crate::timing::kernels::{
    ElementwiseKernel, ElementwiseKernelConfig, ElementwiseKernelInput,
    Fp8PerTokenGroupQuantKernel, Fp8PerTokenGroupQuantKernelConfig,
    Fp8PerTokenGroupQuantKernelInput, ResidualRmsNormKernel, ResidualRmsNormKernelConfig,
    ResidualRmsNormKernelInput, SingleGemmKernel, SingleGemmKernelConfig, SingleGemmKernelInput,
};
use crate::timing::{
    BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, LeafMetrics, PerfApiBridge, Probe,
    SlotInput,
};
use crate::unison::op::compound::Op;

const HIDDEN_DIM: u32 = 6144;
const INTERMEDIATE_DIM: u32 = 12288;

#[cfg(test)]
const SOURCE_ORDER: [&str; 6] = [
    "post_attn_add_rms_norm",
    "gate_up_input_quant",
    "gate_up_proj",
    "silu_and_mul",
    "down_input_quant",
    "down_proj",
];

/// Raw GLM-5.2 dense-FFN identity. This worklet owns one rank-local compute
/// segment; the architecture owns the following collective boundary.
#[derive(Clone, Debug)]
pub struct VllmGlm52DenseFfnLocalWorkletConfig {
    /// Backends for the pre-GEMM activation quantisation. Unused when
    /// `gemm_dtype` is BF16.
    pub fp8_quant_backends: Vec<&'static str>,
    pub residual_norm_backends: Vec<&'static str>,
    pub gemm_backends: Vec<&'static str>,
    pub elementwise_backends: Vec<&'static str>,
    pub tp_size: u16,
    pub gpu_name: String,
    pub hidden_dim: Dim,
    pub intermediate_dim: Dim,
    /// Base activation/norm dtype. GEMM leaves use `gemm_dtype`.
    pub dtype: DType,
    pub gemm_dtype: DType,
}

/// Pure resolved data with every atomic child config fully baked.
#[derive(Clone, Debug)]
pub struct VllmGlm52DenseFfnLocalWorkletResolved {
    pub raw_cfg: VllmGlm52DenseFfnLocalWorkletConfig,
    pub post_attn_add_rms_norm: ResidualRmsNormKernelConfig,
    /// `Some` exactly when `gemm_dtype` is FP8.
    pub gate_up_input_quant: Option<Fp8PerTokenGroupQuantKernelConfig>,
    pub gate_up_proj: SingleGemmKernelConfig,
    pub silu_and_mul: ElementwiseKernelConfig,
    pub down_input_quant: Option<Fp8PerTokenGroupQuantKernelConfig>,
    pub down_proj: SingleGemmKernelConfig,
}

#[derive(Clone, Debug, Default)]
pub struct VllmGlm52DenseFfnLocalWorkletInput {
    pub batch_tokens: u32,
}

pub struct VllmGlm52DenseFfnLocalWorklet {
    pub name: String,
    pub post_attn_add_rms_norm: Op<ResidualRmsNormKernel>,
    pub gate_up_input_quant: Option<Op<Fp8PerTokenGroupQuantKernel>>,
    pub gate_up_proj: Op<SingleGemmKernel>,
    pub silu_and_mul: Op<ElementwiseKernel>,
    pub down_input_quant: Option<Op<Fp8PerTokenGroupQuantKernel>>,
    pub down_proj: Op<SingleGemmKernel>,
    resolved: VllmGlm52DenseFfnLocalWorkletResolved,
}

impl VllmGlm52DenseFfnLocalWorklet {
    /// Resolve the one supported GLM-5.2 dense-FFN identity without touching a
    /// bridge, GPU, cache, or `Arc`.
    pub fn resolve_config(
        cfg: &VllmGlm52DenseFfnLocalWorkletConfig,
    ) -> VllmGlm52DenseFfnLocalWorkletResolved {
        validate_config(cfg).unwrap_or_else(|reason| {
            panic!("invalid VllmGlm52DenseFfnLocalWorkletConfig: {reason}")
        });

        let intermediate_per_rank =
            cfg.intermediate_dim.clone() / Dim::param("ffn_tp", u32::from(cfg.tp_size));
        let dtype_bytes = cfg.dtype.size_bytes();
        let gate_up_n = checked_product("gate_up_proj.n", &[2, intermediate_per_rank.get()])
            .expect("validated GLM-5.2 gate/up dimensions must fit u32");
        let silu_input_bytes = checked_product(
            "silu_and_mul.input_bytes_per_token",
            &[2, intermediate_per_rank.get(), dtype_bytes],
        )
        .expect("validated GLM-5.2 SiLU input byte rate must fit u32");
        let silu_output_bytes = checked_product(
            "silu_and_mul.output_bytes_per_token",
            &[intermediate_per_rank.get(), dtype_bytes],
        )
        .expect("validated GLM-5.2 SiLU output byte rate must fit u32");

        // One activation quantisation per dense FP8 GEMM: the hidden row
        // feeding gate_up, then the SiLU output feeding down.
        //
        // Dense linears go through vLLM's `per_token_group_quant_8bit_kernel`;
        // only the routed grouped GEMM uses TensorRT-LLM's `scale_1x128_kernel`
        // (see the sibling shared-expert worklet for the measurement).
        let quant_config = |hidden_size: Dim| {
            (cfg.gemm_dtype == DType::Fp8E4m3).then(|| Fp8PerTokenGroupQuantKernelConfig {
                backends: cfg.fp8_quant_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                hidden_size,
                group_size: 128,
                input_dtype: cfg.dtype,
                scale_format: "ue8m0_column_major".to_string(),
            })
        };

        VllmGlm52DenseFfnLocalWorkletResolved {
            gate_up_input_quant: quant_config(cfg.hidden_dim.clone()),
            down_input_quant: quant_config(intermediate_per_rank.clone()),
            post_attn_add_rms_norm: ResidualRmsNormKernelConfig {
                backends: cfg.residual_norm_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                hidden: cfg.hidden_dim.clone(),
                dtype: cfg.dtype,
            },
            gate_up_proj: SingleGemmKernelConfig {
                backends: cfg.gemm_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                n: gate_up_n.into(),
                k: cfg.hidden_dim.clone(),
                dtype: cfg.gemm_dtype,
            },
            silu_and_mul: ElementwiseKernelConfig {
                backends: cfg.elementwise_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                input_bytes_per_token: silu_input_bytes.into(),
                output_bytes_per_token: silu_output_bytes.into(),
            },
            down_proj: SingleGemmKernelConfig {
                backends: cfg.gemm_backends.clone(),
                gpu_name: cfg.gpu_name.clone(),
                n: cfg.hidden_dim.clone(),
                k: intermediate_per_rank,
                dtype: cfg.gemm_dtype,
            },
            raw_cfg: cfg.clone(),
        }
    }

    pub fn build(
        name: String,
        resolved: VllmGlm52DenseFfnLocalWorkletResolved,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        let post_attn_add_rms_norm = build_atomic(
            &name,
            "post_attn_add_rms_norm",
            resolved.post_attn_add_rms_norm.clone(),
            ResidualRmsNormKernel::build,
            bridge,
        )?;
        let gate_up_input_quant = resolved
            .gate_up_input_quant
            .clone()
            .map(|config| {
                build_atomic(
                    &name,
                    "gate_up_input_quant",
                    config,
                    Fp8PerTokenGroupQuantKernel::build,
                    bridge,
                )
            })
            .transpose()?;
        let gate_up_proj = build_atomic(
            &name,
            "gate_up_proj",
            resolved.gate_up_proj.clone(),
            SingleGemmKernel::build,
            bridge,
        )?;
        let silu_and_mul = build_atomic(
            &name,
            "silu_and_mul",
            resolved.silu_and_mul.clone(),
            ElementwiseKernel::build,
            bridge,
        )?;
        let down_input_quant = resolved
            .down_input_quant
            .clone()
            .map(|config| {
                build_atomic(
                    &name,
                    "down_input_quant",
                    config,
                    Fp8PerTokenGroupQuantKernel::build,
                    bridge,
                )
            })
            .transpose()?;
        let down_proj = build_atomic(
            &name,
            "down_proj",
            resolved.down_proj.clone(),
            SingleGemmKernel::build,
            bridge,
        )?;

        Ok(Self {
            name,
            post_attn_add_rms_norm,
            gate_up_input_quant,
            gate_up_proj,
            silu_and_mul,
            down_input_quant,
            down_proj,
            resolved,
        })
    }

    pub fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        CostNode::Labeled {
            label: worklet_label(&self.name, &self.resolved.raw_cfg),
            child: Box::new(CostNode::Sum(
                [
                    Some(self.post_attn_add_rms_norm.compile(builder)),
                    self.gate_up_input_quant
                        .as_ref()
                        .map(|quant| quant.compile(builder)),
                    Some(self.gate_up_proj.compile(builder)),
                    Some(self.silu_and_mul.compile(builder)),
                    self.down_input_quant
                        .as_ref()
                        .map(|quant| quant.compile(builder)),
                    Some(self.down_proj.compile(builder)),
                ]
                .into_iter()
                .flatten()
                .collect(),
            )),
        }
    }

    pub fn eval(&self, input: &VllmGlm52DenseFfnLocalWorkletInput, ev: &mut Evaluator) {
        self.eval_with_post_attn_norm(input, true, ev);
    }

    /// Keep the fixed leading norm slot while allowing L4 to zero it when the
    /// preceding all-reduce owns the fused residual-RMSNorm boundary.
    pub fn eval_with_post_attn_norm(
        &self,
        input: &VllmGlm52DenseFfnLocalWorkletInput,
        include_post_attn_norm: bool,
        ev: &mut Evaluator,
    ) {
        let work = work_inputs(input.batch_tokens);
        let zero = input.batch_tokens == 0;

        eval_atomic_or_zero(
            &self.post_attn_add_rms_norm,
            work.post_attn_add_rms_norm,
            zero || !include_post_attn_norm,
            ev,
        );
        if let Some(quant) = &self.gate_up_input_quant {
            eval_atomic_or_zero(quant, work.input_quant.clone(), zero, ev);
        }
        eval_atomic_or_zero(&self.gate_up_proj, work.gate_up_proj, zero, ev);
        eval_atomic_or_zero(&self.silu_and_mul, work.silu_and_mul, zero, ev);
        if let Some(quant) = &self.down_input_quant {
            eval_atomic_or_zero(quant, work.input_quant.clone(), zero, ev);
        }
        eval_atomic_or_zero(&self.down_proj, work.down_proj, zero, ev);
    }
}

struct WorkInputs {
    post_attn_add_rms_norm: ResidualRmsNormKernelInput,
    /// Both quant leaves take the same row count; only the config's
    /// `hidden_size` differs.
    input_quant: Fp8PerTokenGroupQuantKernelInput,
    gate_up_proj: SingleGemmKernelInput,
    silu_and_mul: ElementwiseKernelInput,
    down_proj: SingleGemmKernelInput,
}

fn validate_config(cfg: &VllmGlm52DenseFfnLocalWorkletConfig) -> Result<(), String> {
    if cfg.tp_size == 0 || cfg.intermediate_dim.get() % u32::from(cfg.tp_size) != 0 {
        return Err(format!(
            "intermediate_dim {} must be divisible by positive tp_size {}",
            cfg.intermediate_dim.get(),
            cfg.tp_size
        ));
    }
    for (name, actual, required) in [
        ("hidden_dim", cfg.hidden_dim.get(), HIDDEN_DIM),
        (
            "intermediate_dim",
            cfg.intermediate_dim.get(),
            INTERMEDIATE_DIM,
        ),
    ] {
        if actual != required {
            return Err(format!("{name} must be {required}, got {actual}"));
        }
    }
    if cfg.dtype != DType::Bf16 {
        return Err(format!(
            "dtype must be {}, got {}",
            DType::Bf16.as_str(),
            cfg.dtype.as_str()
        ));
    }
    if !matches!(cfg.gemm_dtype, DType::Bf16 | DType::Fp8E4m3) {
        return Err(format!(
            "gemm_dtype must be {} or {}, got {}",
            DType::Bf16.as_str(),
            DType::Fp8E4m3.as_str(),
            cfg.gemm_dtype.as_str()
        ));
    }
    Ok(())
}

fn checked_product(name: &str, factors: &[u32]) -> Result<u32, String> {
    factors.iter().try_fold(1_u32, |value, &factor| {
        value
            .checked_mul(factor)
            .ok_or_else(|| format!("{name} overflows u32"))
    })
}

fn work_inputs(batch_tokens: u32) -> WorkInputs {
    WorkInputs {
        post_attn_add_rms_norm: ResidualRmsNormKernelInput { m: batch_tokens },
        input_quant: Fp8PerTokenGroupQuantKernelInput {
            num_tokens: batch_tokens,
        },
        gate_up_proj: SingleGemmKernelInput { m: batch_tokens },
        silu_and_mul: ElementwiseKernelInput {
            num_tokens: batch_tokens,
        },
        down_proj: SingleGemmKernelInput { m: batch_tokens },
    }
}

fn worklet_label(name: &str, cfg: &VllmGlm52DenseFfnLocalWorkletConfig) -> String {
    format!(
        "{name} (VllmGlm52DenseFfnLocalWorklet) [local rank; tp={}; hidden={}; intermediate/rank={}]",
        cfg.tp_size,
        cfg.hidden_dim,
        cfg.intermediate_dim.get() / u32::from(cfg.tp_size)
    )
}

fn build_atomic<K, C, F>(
    parent: &str,
    suffix: &str,
    config: C,
    build: F,
    bridge: &PerfApiBridge,
) -> Result<Op<K>, BuildError>
where
    K: Probe,
    F: FnOnce(String, C, &PerfApiBridge) -> Result<K, BuildError>,
{
    let name = format!("{parent}.{suffix}");
    Ok(Op::new(
        name.clone(),
        Arc::new(build(name, config, bridge)?),
    ))
}

fn eval_atomic_or_zero<K>(op: &Op<K>, input: K::Input, zero: bool, ev: &mut Evaluator)
where
    K: Probe,
    K::Input: Clone + Into<SlotInput>,
{
    let metrics = if zero {
        LeafMetrics::ZERO
    } else {
        op.kernel.eval(&input)
    };
    ev.push(metrics, || input.clone().into());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> VllmGlm52DenseFfnLocalWorkletConfig {
        VllmGlm52DenseFfnLocalWorkletConfig {
            fp8_quant_backends: vec!["flashinfer_trtllm"],
            residual_norm_backends: vec!["vllm_cuda"],
            gemm_backends: vec!["torch"],
            elementwise_backends: vec!["triton"],
            tp_size: 1,
            gpu_name: "NVIDIA H200".to_string(),
            hidden_dim: Dim::param("hidden_dim", HIDDEN_DIM),
            intermediate_dim: Dim::param("intermediate_dim", INTERMEDIATE_DIM),
            dtype: DType::Bf16,
            gemm_dtype: DType::Bf16,
        }
    }

    #[test]
    fn source_order_is_exact_local_and_excludes_other_sections() {
        assert_eq!(
            SOURCE_ORDER,
            [
                "post_attn_add_rms_norm",
                "gate_up_input_quant",
                "gate_up_proj",
                "silu_and_mul",
                "down_input_quant",
                "down_proj",
            ]
        );
        assert_eq!(SOURCE_ORDER.len(), 6);
        for forbidden in [
            "attention",
            "router",
            "moe",
            "all_reduce",
            "communication",
            "mtp",
        ] {
            assert!(!SOURCE_ORDER.iter().any(|child| child.contains(forbidden)));
        }
    }

    #[test]
    fn resolve_bakes_exact_glm_shapes_bytes_and_backend_roles() {
        let r = VllmGlm52DenseFfnLocalWorklet::resolve_config(&cfg());

        assert_eq!(r.raw_cfg.hidden_dim, HIDDEN_DIM);
        assert_eq!(r.raw_cfg.intermediate_dim, INTERMEDIATE_DIM);
        assert_eq!(r.raw_cfg.dtype, DType::Bf16);
        assert_eq!(r.post_attn_add_rms_norm.hidden, HIDDEN_DIM);
        assert_eq!(r.post_attn_add_rms_norm.dtype, DType::Bf16);
        assert_eq!(r.post_attn_add_rms_norm.backends, vec!["vllm_cuda"]);
        assert_eq!(r.gate_up_proj.n, 24576);
        assert_eq!(r.gate_up_proj.k, 6144);
        assert_eq!(r.gate_up_proj.dtype, DType::Bf16);
        assert_eq!(r.gate_up_proj.backends, vec!["torch"]);
        assert_eq!(r.silu_and_mul.input_bytes_per_token, 49152);
        assert_eq!(r.silu_and_mul.output_bytes_per_token, 24576);
        assert_eq!(r.silu_and_mul.backends, vec!["triton"]);
        assert_eq!(r.down_proj.n, 6144);
        assert_eq!(r.down_proj.k, 12288);
        assert_eq!(r.down_proj.dtype, DType::Bf16);
        assert_eq!(r.down_proj.backends, vec!["torch"]);
        assert_eq!(r.raw_cfg.gpu_name, "NVIDIA H200");
    }

    #[test]
    fn tp4_partitions_only_the_intermediate_dimension() {
        let mut config = cfg();
        config.tp_size = 4;
        let r = VllmGlm52DenseFfnLocalWorklet::resolve_config(&config);

        assert_eq!(r.gate_up_proj.n, 6144);
        assert_eq!(r.gate_up_proj.k, 6144);
        assert_eq!(r.silu_and_mul.input_bytes_per_token, 12288);
        assert_eq!(r.silu_and_mul.output_bytes_per_token, 6144);
        assert_eq!(r.down_proj.n, 6144);
        assert_eq!(r.down_proj.k, 3072);
    }

    #[test]
    fn input_shape_and_zero_case_feed_all_four_leaves_faithfully() {
        let input = VllmGlm52DenseFfnLocalWorkletInput { batch_tokens: 73 };
        let work = work_inputs(input.batch_tokens);
        assert_eq!(work.post_attn_add_rms_norm.m, 73);
        assert_eq!(work.gate_up_proj.m, 73);
        assert_eq!(work.silu_and_mul.num_tokens, 73);
        assert_eq!(work.down_proj.m, 73);

        let zero = work_inputs(0);
        assert_eq!(zero.post_attn_add_rms_norm.m, 0);
        assert_eq!(zero.gate_up_proj.m, 0);
        assert_eq!(zero.silu_and_mul.num_tokens, 0);
        assert_eq!(zero.down_proj.m, 0);
        assert_eq!(
            VllmGlm52DenseFfnLocalWorkletInput::default().batch_tokens,
            0
        );
    }

    #[test]
    fn unsupported_glm_identity_fails_during_pure_resolution() {
        let mut bad_hidden = cfg();
        bad_hidden.hidden_dim = 4096.into();
        assert!(validate_config(&bad_hidden)
            .unwrap_err()
            .contains("hidden_dim must be 6144"));

        let mut bad_intermediate = cfg();
        bad_intermediate.intermediate_dim = 14336.into();
        assert!(validate_config(&bad_intermediate)
            .unwrap_err()
            .contains("intermediate_dim must be 12288"));

        let mut bad_dtype = cfg();
        bad_dtype.dtype = DType::Fp16;
        assert!(validate_config(&bad_dtype)
            .unwrap_err()
            .contains("dtype must be bf16"));
    }

    #[test]
    fn checked_dimension_and_byte_math_rejects_overflow() {
        assert_eq!(checked_product("gate", &[2, 12288]).unwrap(), 24576);
        assert_eq!(checked_product("input", &[2, 12288, 2]).unwrap(), 49152);
        assert_eq!(checked_product("output", &[12288, 2]).unwrap(), 24576);
        assert!(checked_product("overflow", &[u32::MAX, 2])
            .unwrap_err()
            .contains("overflows u32"));
    }

    #[test]
    fn label_documents_rank_local_tp_partition() {
        let label = worklet_label("layer.dense_ffn", &cfg());
        assert!(label.contains("VllmGlm52DenseFfnLocalWorklet"));
        assert!(label.contains("local rank"));
        assert!(label.contains("tp=1"));
        assert!(label.contains("hidden=hidden_dim"));
        assert!(label.contains("intermediate/rank=12288"));
        for forbidden in ["allreduce", "collective"] {
            assert!(!label.contains(forbidden));
        }
    }
}
