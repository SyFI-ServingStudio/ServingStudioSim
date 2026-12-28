//! GLM-5.3-Flash (`Glm5NextForConditionalGeneration`) FP8 block checkpoint on
//! B200, aligned to the vLLM fork's TP4 / EP4 deployment (MTP off), and the
//! same graph for NVIDIA's NVFP4 checkpoint (`glm53_flash_vllm_nvfp4_*`).
//!
//! The checkpoint's `quantization_config` sets each FFN's precision
//! ([`Glm53FlashQuant`]). FP8 block: the dense FFN, shared expert and routed
//! experts are 128x128 FP8. NVFP4 (ModelOpt, `ignore` = attention, routers,
//! shared experts): the dense FFN and routed experts are NVFP4 W4A4 and the
//! shared expert is BF16. Attention projections, the router and lm_head are
//! BF16 in both, and the KV cache is FP8.
//!
//! One rank group of `tp_size` ranks: attention, the dense FFN and the shared
//! expert are tensor-parallel (64 KDA and 64 MLA heads split over the ranks,
//! the indexer's 32 heads replicated). The routed experts follow vLLM's
//! `--enable-expert-parallel`: on, each rank owns 288 / tp whole experts (EP4
//! is the captured deployment); off, every rank owns all 288 experts sliced to
//! 2048 / tp on the intermediate axis (MoE TP). Every sublayer ends in a plain
//! TP all-reduce (`flashinfer_comm.allreduce_fusion`, kAllReduce, MNNVL, up to
//! FlashInfer's workspace cap; NCCL above it, see `TpAllReduce`), 91 per
//! iteration: embedding + 45 attention + 3 dense + 42 MoE; the MoE combine
//! is the same all-reduce in both modes (vLLM `moe_runner.py:504-509` reduces
//! when `tp_size > 1 or ep_size > 1`).
//!
//! MoE TP runs the same callable as EP: vLLM's FP8 oracle tries
//! FLASHINFER_TRTLLM first on SM100 (`fused_moe/oracle/fp8.py:81-96`), whose
//! parallel check admits plain TP (`experts/trtllm_fp8_moe.py:186-193`), and
//! the monolithic `trtllm_fp8_block_scale_moe` call takes
//! `intermediate_size_per_partition` and `local_num_experts`
//! (`trtllm_fp8_moe.py:497-501`). Without EP, `FusedMoEParallelConfig.make`
//! keeps `tp_size` and sets `ep_size = 1` (`fused_moe/config.py:1225-1238`), so
//! the slice is `2048 // tp` (`config.py:1350`): 512 at TP4, 256 at TP8, both
//! multiples of the 128x128 weight block, so no block refinement applies
//! (`oracle/fp8.py:295-298`).
//! The NVFP4 checkpoint's MoE TP runs the monolithic
//! `trtllm_fp4_block_scale_moe` on the same slice; 512 and 256 are multiples of
//! its 16-element group.
//!
//! The 45 layers are hybrid: `linear_attn_config.kda_layers` are Kimi Delta
//! Attention, the rest (every 4th, 3..43) DeepSeek sparse attention with the
//! pooled (kpool) indexer; layers 0-2 carry a dense FFN and 3-44 an MoE. The
//! residual stream is 4-wide mHC: layer 0's attention opens with
//! `mhc_pre_rms_norm`, every later sublayer boundary is one fused
//! `mhc_fused_post_pre_rms_norm`, and the last post runs alone before the
//! `hc_contract` mean and the final RMSNorm.
//!
//! Structure (Scale folds over identical layer groups; costs are order-free):
//!
//! ```text
//! prologue       embedding, all-reduce, hc_expand
//! layer 0        mhc_pre + KDA + AR,   mhc_fused + dense FFN + AR   (x1)
//! layers 1-2     mhc_fused + KDA + AR, mhc_fused + dense FFN + AR   (x2)
//! KDA+MoE        mhc_fused + KDA + AR, mhc_fused + MoE + AR         (x31)
//! DSA+MoE        mhc_fused + DSA + AR, mhc_fused + MoE + AR         (x11)
//! epilogue       terminal mHC post, hc_contract mean, final norm, lm_head
//! ```
//!
//! Attention ranks are symmetric, so one rank is compiled. The MoE is a `Max`
//! over the EP ranks' ranked routed workloads; inside each rank the shared
//! expert is a parallel branch, `Sum[Max[shared, routed], shared_serial]`,
//! filled on the aux-stream copy when the batch has at most 256 tokens and on
//! the serial copy otherwise (vLLM `shared_experts.py`).
//!
//! lm_head and sampling are outside the capture's forward phase; the BF16
//! lm_head GEMM over one row per request is kept, as in the GLM-5.3 DFlash2
//! arch, so a unified worker is charged for it.

use std::path::Path;

use anyhow::{ensure, Context, Result};
use serde_json::Value;

use crate::arch::contract::{split_short_appends, IterwiseUnifiedModel, UnifiedArchInput};
use crate::arch::kv_layout::{
    ElementType, EngineOverhead, KvCacheLayout, KvCachePart, KvElements, KvPrecision,
};
use crate::arch::weight_layout::WeightLayout;
use crate::common::Fabric;
use crate::op::mhc::{MhcTerminalPostConfig, MhcTerminalPostInput, MhcTerminalPostOp};
use crate::op::Op;
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::kernels::all_reduce_fusion::fused_all_reduce_refusal;
use crate::timing::kernels::{
    AllReduceFusionKernel, AllReduceFusionKernelConfig, AllReduceFusionKernelInput,
    AllReduceFusionSpec, AllReduceKernel, AllReduceKernelConfig, AllReduceKernelInput,
    ElementwiseKernel, ElementwiseKernelConfig, ElementwiseKernelInput, GemmFp32OutputKernel,
    GemmFp32OutputKernelInput,
    KdaRecoverSSMCommitKernelConfig, MhcFusedPostPreRmsNormKernel, MhcPreRmsNormKernel,
    MhcRmsNormKernelConfig, MhcRmsNormKernelInput, RmsNormKernel, RmsNormKernelConfig,
    RmsNormKernelInput, SingleGemmKernel, SingleGemmKernelConfig, SingleGemmKernelInput,
};
use crate::timing::{
    BuildError, CostManifest, CostNode, CostTree, CostTreeBuilder, Dim, Evaluator, FlatCostNode,
    LeafMetrics, PerfApiBridge, Probe, SlotInput,
};
use crate::worklet::glm53_common::push_or_zero;
use crate::worklet::deepseek_v41_common::all_gather_as_all_reduce_bytes;
use crate::worklet::{
    DsaGlue, Glm53DsaAttnLocalWorklet, Glm53DsaAttnLocalWorkletConfig,
    Glm53DsaAttnLocalWorkletInput, Glm53DsaAttnLocalWorkletResolved, Glm53KdaAttnLocalWorklet,
    Glm53KdaAttnLocalWorkletConfig, Glm53KdaAttnLocalWorkletInput,
    Glm53KdaAttnLocalWorkletResolved, Glm53MlpLocalWorklet, Glm53MlpLocalWorkletConfig,
    Glm53MlpLocalWorkletInput, Glm53MlpLocalWorkletResolved, Glm53MoeRouterLocalWorklet,
    Glm53MoeRouterLocalWorkletConfig, Glm53MoeRouterLocalWorkletInput, Glm53RoutedMoeLocalWorklet,
    Glm53RoutedMoeLocalWorkletConfig, Glm53RoutedMoeLocalWorkletInput,
    Glm53RoutedMoeLocalWorkletResolved, Glm53WeightPrecision, RECOVERSSM_CUTE_BACKENDS,
};

const ARCH_KIND: &str = "glm53_flash_vllm_fp8_kda_dsa_moe";
pub(crate) const ACTIVATION_DTYPE: DType = DType::Bf16;
/// Sparse page-table width: `round_up(index_topk + index_kpool - 1, 128)`.
pub(crate) const SELECTED_K: u32 = 2176;
pub(crate) const CACHE_BLOCK_SIZE: u32 = 64;
/// vLLM runs the shared expert on an aux stream at or below this batch size.
pub(crate) const SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD: u32 = 256;
/// `Parallel{overlap}` of the aux-stream shared expert against its routed slice.
/// The two streams contend for SMs and HBM: decode's routed and shared kernels
/// each run 15-75% above their isolated profile.db rows, while the serial
/// (T > 256) copies match within 2%. Measured union / isolated max over
/// decode: 1.091 (20260924_0, bs 32) and 1.129 (20260925_0 diverse_100,
/// bs 1-24, graph-padded) -> 1/0.9.
pub(crate) const SHARED_EXPERTS_STREAM_OVERLAP: f32 = 0.9;

const BF16_GEMM_BACKENDS: &[&str] = &["torch_linear_vllm"];
const FP8_GEMM_BACKENDS: &[&str] = &["deepgemm"];
const FP8_QUANT_BACKENDS: &[&str] = &["vllm_cuda"];
const ROUTER_GEMM_BACKENDS: &[&str] = &["torch_cublas"];
const FP32_GEMM_BACKENDS: &[&str] = &["torch_cublas"];
const ELEMENTWISE_BACKENDS: &[&str] = &["triton"];
/// The fork runs the DSA index plumbing as eager torch ops.
pub const EAGER_TORCH_BACKENDS: &[&str] = &["torch_vllm"];
/// `a1q_scale.t().contiguous()` is a strided torch copy.
const SCALE_TRANSPOSE_BACKENDS: &[&str] = STRIDED_COPY_BACKENDS;
const STRIDED_COPY_BACKENDS: &[&str] = &["torch_strided_copy"];
/// Row width the logits copy is priced at: elementwise rows are keyed by total
/// bytes, and this width is profiled for the strided copy.
const LOGITS_COPY_PRICED_ROW_BYTES: u32 = 4096;
const FP8_QUANT_GROUP_SIZE: u32 = 128;
pub(crate) const MHC_BACKENDS: &[&str] = &["vllm_tilelang"];
const RMS_NORM_BACKENDS: &[&str] = &["vllm_cuda"];
const KDA_BACKENDS: &[&str] = &["vllm_triton"];
/// The fork's FLA `chunk_kda_with_fused_gate`.
const KDA_PREFILL_BACKENDS: &[&str] = &["vllm_triton"];
/// vLLM's one varlen `causal_conv1d_fn` launch.
const CONV_PREFILL_BACKENDS: &[&str] = &["vllm_triton"];
const CONV_DECODE_BACKENDS: &[&str] = &["vllm_triton"];
const QKV_NORM_BACKENDS: &[&str] = &["vllm_triton"];
const Q_ABSORB_BACKENDS: &[&str] = &["torch_mla_q_absorb_no_rope"];
const V_UP_BACKENDS: &[&str] = &["torch_mla_v_up_unpadded"];
const MQA_LOGITS_BACKENDS: &[&str] = &["deepgemm_fp8"];
const TOPK_BACKENDS: &[&str] = &["vllm_cuda"];
/// vLLM's `top_k_per_row_prefill`.
const TOPK_PREFILL_BACKENDS: &[&str] = &["vllm_cuda"];
/// The fork's `fp8_fp4_mqa_logits` is DeepGEMM's `sm100_mqa_logits`; the
/// packaged `deepgemm_fp8` rows time the same kernel (0.573 ms at 2048 x 65536
/// against 0.55 ms measured at a 261K-token context in capture 20260925_4).
const MQA_LOGITS_PREFILL_BACKENDS: &[&str] = &["deepgemm_fp8"];
const SPARSE_ATTN_BACKENDS: &[&str] = &["flashinfer_trtllm_fp8"];
const MLA_APPEND_BACKENDS: &[&str] = &["vllm_cuda"];
const INDEX_REMAP_BACKENDS: &[&str] = &["vllm_triton"];
/// The fork's `fwht128_quant_fp8` (`glm5next/nvidia/ops/kpool_compress.py`),
/// one `_fwht_quant_kernel` launch per DSA layer in the TP4 capture.
const HADAMARD_QUANT_BACKENDS: &[&str] = &["vllm_triton"];
/// The absorbed query's `_DecodeConcatQuantFP8` (`QuantFP8.forward_cuda`,
/// per-tensor static): one `scaled_fp8_quant_kernel_strided_group_shape`.
const STATIC_QUANT_BACKENDS: &[&str] = &["vllm_cuda"];
/// The fork's `kpool_decode_update_and_maybe_write_cache_batched`, one
/// `_kpool_decode_update_batched_kernel` launch per decode step.
const POOLED_INDEX_UPDATE_BACKENDS: &[&str] = &["vllm_fork_triton"];
const FUSED_MOE_BACKENDS: &[&str] = &["flashinfer_trtllm_fp8_block_sm100"];
/// vLLM passes `RoutingMethodType.DeepSeekV3` for this sigmoid + bias,
/// single-group router on both the FP8 block and the NVFP4 MoE path
/// (`router/grouped_topk_router.py:275-284`).
const ROUTING_METHOD: &str = "deepseek_v3";
const NVFP4_QUANT_BACKENDS: &[&str] = &["vllm_cuda"];
/// vLLM's default NVFP4 linear on SM100 (`FlashInferCuteDslNvFp4LinearKernel`).
const NVFP4_GEMM_BACKENDS: &[&str] = &["flashinfer_cutedsl"];
const NVFP4_FUSED_MOE_BACKENDS: &[&str] = &["flashinfer_trtllm_sm100"];
const ALL_REDUCE_BACKENDS: &[&str] = &["flashinfer_mnnvl"];
const LARGE_ALL_REDUCE_BACKENDS: &[&str] = &["nccl"];

/// The checkpoint's dimensions, read strictly from its `config.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct Glm53FlashModelCfg {
    pub hidden: u32,
    pub num_layers: u32,
    pub kda_layers: Vec<u32>,
    pub first_k_dense_replace: u32,
    pub kda_num_heads: u32,
    pub kda_head_dim: u32,
    pub short_conv_kernel_size: u32,
    pub num_attention_heads: u32,
    pub q_lora_rank: u32,
    pub kv_lora_rank: u32,
    pub qk_nope_head_dim: u32,
    pub v_head_dim: u32,
    pub index_n_heads: u32,
    pub index_head_dim: u32,
    pub index_topk: u32,
    pub index_kpool: u32,
    pub intermediate_size: u32,
    pub moe_intermediate_size: u32,
    pub n_routed_experts: u32,
    pub num_experts_per_tok: u32,
    pub n_shared_experts: u32,
    pub n_group: u32,
    pub topk_group: u32,
    /// `routed_scaling_factor` as an exact fraction.
    pub routed_scaling: (u32, u32),
    pub hc_mult: u32,
    pub rms_norm_eps: f64,
    pub vocab_size: u32,
    pub quant: Glm53FlashQuant,
}

/// The checkpoint's weight quantization, from its `quantization_config`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Glm53FlashQuant {
    /// `quant_method: fp8`, 128x128 blocks: dense FFN, shared and routed
    /// experts FP8 (`zai-org/GLM-5.3-Flash-FP8`).
    Fp8Block,
    /// ModelOpt NVFP4 W4A4, 16-element groups: dense FFN and routed experts
    /// NVFP4, shared expert BF16 (`nvidia/GLM-5.3-Flash-NVFP4`).
    Nvfp4,
}

impl Glm53FlashQuant {
    /// The modeled schemes only. A config that converts a different module set
    /// (attention, routers or the shared expert) is refused, not approximated.
    fn from_config(cfg: &Value, num_layers: u32, first_k_dense_replace: u32) -> Result<Self> {
        let quant = cfg
            .get("quantization_config")
            .context("GLM-5.3-Flash is modeled for a quantized checkpoint; config has no quantization_config")?;
        match quant.get("quant_method").and_then(Value::as_str) {
            Some("fp8") => {
                let block = quant.get("weight_block_size");
                ensure!(
                    block == Some(&serde_json::json!([128, 128])),
                    "GLM-5.3-Flash FP8 is modeled with 128x128 weight blocks, got {block:?}"
                );
                Ok(Self::Fp8Block)
            }
            Some("modelopt") => {
                Self::check_nvfp4(quant, num_layers, first_k_dense_replace)?;
                Ok(Self::Nvfp4)
            }
            other => anyhow::bail!("GLM-5.3-Flash quant_method {other:?} is not modeled"),
        }
    }

    /// ModelOpt NVFP4 as `nvidia/GLM-5.3-Flash-NVFP4` ships it: 16-element
    /// FP4 groups for weights and activations, FP8 KV, and an `ignore` list
    /// that leaves exactly every layer's attention and every MoE layer's
    /// router and shared expert BF16. Every other entry must name a module
    /// outside the decoder body (`lm_head`, embeddings, vision tower, layers at
    /// or past `num_hidden_layers`, i.e. MTP).
    fn check_nvfp4(quant: &Value, num_layers: u32, first_k_dense_replace: u32) -> Result<()> {
        ensure!(
            quant.get("quant_algo").and_then(Value::as_str) == Some("NVFP4"),
            "GLM-5.3-Flash ModelOpt is modeled for quant_algo NVFP4"
        );
        if let Some(groups) = quant.get("config_groups").and_then(Value::as_object) {
            for (name, group) in groups {
                for side in ["weights", "input_activations"] {
                    let size = group.pointer(&format!("/{side}/group_size"));
                    ensure!(
                        size == Some(&serde_json::json!(16)),
                        "GLM-5.3-Flash NVFP4 is modeled with 16-element groups; \
                         config_groups.{name}.{side}.group_size is {size:?}"
                    );
                }
            }
        }
        if let Some(kv) = quant.get("kv_cache_scheme").filter(|kv| !kv.is_null()) {
            ensure!(
                kv.get("num_bits") == Some(&serde_json::json!(8)),
                "GLM-5.3-Flash NVFP4 is modeled with an 8-bit KV cache, got {kv}"
            );
        }
        let entries = quant
            .get("ignore")
            .and_then(Value::as_array)
            .context("ModelOpt NVFP4 config needs an `ignore` list")?;
        // Per body layer: [self_attn*, mlp.gate, mlp.shared_experts*] seen.
        let mut seen = vec![[false; 3]; num_layers as usize];
        for entry in entries {
            let entry = entry
                .as_str()
                .context("ModelOpt `ignore` entries must be strings")?;
            let body = entry.split_once("layers.").and_then(|(prefix, rest)| {
                let digits = rest
                    .find(|c: char| !c.is_ascii_digit())
                    .unwrap_or(rest.len());
                let layer: u32 = rest[..digits].parse().ok()?;
                Some((prefix, layer, &rest[digits..]))
            });
            match body {
                Some((prefix, layer, "*"))
                    if layer >= num_layers && (prefix.is_empty() || prefix.ends_with('.')) => {}
                Some((_, layer, suffix)) if layer < num_layers => {
                    let module = match suffix {
                        ".self_attn*" => 0,
                        ".mlp.gate" | ".mlp.shared_experts*" if layer >= first_k_dense_replace => {
                            if suffix == ".mlp.gate" {
                                1
                            } else {
                                2
                            }
                        }
                        _ => anyhow::bail!(
                            "GLM-5.3-Flash NVFP4 does not model `ignore` entry {entry:?}: \
                             only attention, MoE routers and shared experts stay BF16"
                        ),
                    };
                    seen[layer as usize][module] = true;
                }
                Some(_) => {
                    anyhow::bail!("GLM-5.3-Flash NVFP4 does not model `ignore` entry {entry:?}")
                }
                None => ensure!(
                    entry == "lm_head"
                        || entry.ends_with("embed_tokens")
                        || entry.ends_with("visual*"),
                    "GLM-5.3-Flash NVFP4 does not model `ignore` entry {entry:?}"
                ),
            }
        }
        for (layer, [attn, gate, shared]) in seen.into_iter().enumerate() {
            let moe = layer as u32 >= first_k_dense_replace;
            ensure!(
                attn,
                "GLM-5.3-Flash NVFP4 is modeled with layer {layer} self_attn* left BF16"
            );
            ensure!(
                !moe || (gate && shared),
                "GLM-5.3-Flash NVFP4 is modeled with layer {layer} mlp.gate and \
                 mlp.shared_experts* left BF16"
            );
        }
        Ok(())
    }

    /// The arch-tag word for this scheme.
    pub fn tag(self) -> &'static str {
        match self {
            Self::Fp8Block => "fp8",
            Self::Nvfp4 => "nvfp4",
        }
    }
}

impl Glm53FlashModelCfg {
    pub fn from_json(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading GLM-5.3-Flash config {}", path.display()))?;
        let root: Value = serde_json::from_str(&text)
            .with_context(|| format!("parsing GLM-5.3-Flash config {}", path.display()))?;
        Self::from_value(&root)
    }

    pub fn from_value(root: &Value) -> Result<Self> {
        let cfg = root.get("text_config").unwrap_or(root);
        let u = |key: &str| -> Result<u32> {
            let value = cfg.get(key).and_then(Value::as_u64).with_context(|| {
                format!("GLM-5.3-Flash config field `{key}` must be an integer")
            })?;
            u32::try_from(value).with_context(|| format!("`{key}` exceeds u32"))
        };
        let f = |key: &str| -> Result<f64> {
            cfg.get(key)
                .and_then(Value::as_f64)
                .with_context(|| format!("GLM-5.3-Flash config field `{key}` must be a number"))
        };
        let model_type = cfg.get("model_type").and_then(Value::as_str).unwrap_or("");
        ensure!(
            model_type == "glm5_next_text" || model_type == "glm5_next",
            "GLM-5.3-Flash arches require a glm5_next config, got model_type {model_type:?}"
        );
        let linear = cfg
            .get("linear_attn_config")
            .context("GLM-5.3-Flash config needs linear_attn_config")?;
        let lu = |key: &str| -> Result<u32> {
            let value = linear
                .get(key)
                .and_then(Value::as_u64)
                .with_context(|| format!("linear_attn_config.{key} must be an integer"))?;
            u32::try_from(value).with_context(|| format!("linear_attn_config.{key} exceeds u32"))
        };
        let kda_layers: Vec<u32> = linear
            .get("kda_layers")
            .and_then(Value::as_array)
            .context("linear_attn_config.kda_layers must be an array")?
            .iter()
            .map(|layer| {
                layer
                    .as_u64()
                    .and_then(|layer| u32::try_from(layer).ok())
                    .context("kda_layers entries must be u32")
            })
            .collect::<Result<_>>()?;
        let routed_scaling_factor = f("routed_scaling_factor")?;
        let doubled = routed_scaling_factor * 2.0;
        ensure!(
            doubled.fract() == 0.0 && doubled > 0.0,
            "routed_scaling_factor {routed_scaling_factor} must be a positive multiple of 1/2"
        );
        let model = Self {
            hidden: u("hidden_size")?,
            num_layers: u("num_hidden_layers")?,
            kda_layers,
            first_k_dense_replace: u("first_k_dense_replace")?,
            kda_num_heads: lu("num_heads")?,
            kda_head_dim: lu("head_dim")?,
            short_conv_kernel_size: lu("short_conv_kernel_size")?,
            num_attention_heads: u("num_attention_heads")?,
            q_lora_rank: u("q_lora_rank")?,
            kv_lora_rank: u("kv_lora_rank")?,
            qk_nope_head_dim: u("qk_nope_head_dim")?,
            v_head_dim: u("v_head_dim")?,
            index_n_heads: u("index_n_heads")?,
            index_head_dim: u("index_head_dim")?,
            index_topk: u("index_topk")?,
            index_kpool: u("index_kpool")?,
            intermediate_size: u("intermediate_size")?,
            moe_intermediate_size: u("moe_intermediate_size")?,
            n_routed_experts: u("n_routed_experts")?,
            num_experts_per_tok: u("num_experts_per_tok")?,
            n_shared_experts: u("n_shared_experts")?,
            n_group: u("n_group")?,
            topk_group: u("topk_group")?,
            routed_scaling: (doubled as u32, 2),
            hc_mult: u("hc_mult")?,
            rms_norm_eps: f("rms_norm_eps")?,
            vocab_size: u("vocab_size")?,
            // HF nests the text model under `text_config` and keeps
            // `quantization_config` at the top level.
            quant: Glm53FlashQuant::from_config(
                if cfg.get("quantization_config").is_some() {
                    cfg
                } else {
                    root
                },
                u("num_hidden_layers")?,
                u("first_k_dense_replace")?,
            )?,
        };
        ensure!(
            u("qk_rope_head_dim")? == 0,
            "GLM-5.3-Flash arches model the no-rope MLA latent; qk_rope_head_dim must be 0"
        );
        ensure!(
            model.n_shared_experts == 1,
            "exactly one shared expert is modeled"
        );
        ensure!(
            model
                .kda_layers
                .iter()
                .all(|&layer| layer < model.num_layers),
            "kda_layers must index model layers"
        );
        ensure!(
            model.first_k_dense_replace <= model.num_layers,
            "first_k_dense_replace exceeds num_hidden_layers"
        );
        Ok(model)
    }

    pub(crate) fn is_kda(&self, layer: u32) -> bool {
        self.kda_layers.contains(&layer)
    }

    pub(crate) fn is_dense(&self, layer: u32) -> bool {
        layer < self.first_k_dense_replace
    }

    pub fn num_dsa_layers(&self) -> u32 {
        (0..self.num_layers).filter(|&l| !self.is_kda(l)).count() as u32
    }

    pub fn num_moe_layers(&self) -> u32 {
        self.num_layers - self.first_k_dense_replace
    }
}

/// Deployment layout: one tensor-parallel rank group.
#[derive(Clone, Debug)]
pub struct Glm53FlashVllmParallel {
    pub tp_size: u16,
    /// vLLM `--enable-expert-parallel`: routed experts EP = TP when on, sliced
    /// on the intermediate axis over the TP ranks when off.
    pub enable_expert_parallel: bool,
    pub max_model_len: u32,
    pub gpu_name: String,
    /// vLLM `--cudagraph-capture-sizes`; empty runs eager (no padding).
    pub cudagraph_capture_sizes: Vec<u32>,
    pub kernel_path: Glm53FlashKernelPath,
}

/// Which vLLM code path the layers follow where the fork this arch was
/// captured on (3f667d7) and current vLLM differ in more than a kernel's
/// backend. Backends are chosen per kernel through the run config's
/// `backends` override, like every other arch's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Glm53FlashKernelPath {
    /// Whether the DSA layers pay the fork's `q_concat` and output
    /// `masked_fill_` copies.
    pub mla_layout_copies: bool,
    /// Whether a FlashKDA prefill pays the q/k/v `.contiguous()` copies.
    pub kda_qkv_copies: bool,
    /// vLLM `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB`.
    pub indexer_max_logits_mb: u32,
}

impl Default for Glm53FlashKernelPath {
    /// The captured fork.
    fn default() -> Self {
        Self {
            mla_layout_copies: true,
            // The capture has no FlashKDA path to copy for; no copy is what
            // vLLM does since 602811546b.
            kda_qkv_copies: false,
            indexer_max_logits_mb: 512,
        }
    }
}

/// The prefill kernels an engine built on this graph runs where they differ
/// from the vLLM fork's (this file's `*_BACKENDS`). Each list prices at its
/// fastest measured row per shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Glm53FlashPrefillKernels {
    /// KDA chunked prefill (`kda.chunk_prefill`).
    pub kda_chunk_prefill: &'static [&'static str],
    /// KDA short causal conv over prefill tokens (`kda.short_conv_prefill`).
    pub kda_conv_prefill: &'static [&'static str],
    /// Every fused mHC post + pre boundary (`*_mhc_post_pre`); the first pre
    /// and the terminal post stay TileLang.
    pub mhc_post_pre: &'static [&'static str],
    /// The DSA indexer's prefill top-k (`dsa.indexer.topk_prefill`).
    pub dsa_topk_prefill: &'static [&'static str],
}

/// SSEngine's prefill (pp-impl, the engine `presets/tuned_engine/GLM-5.3-Flash-NVFP4/b200_pp4_prefill.yaml`
/// replicates): the roles its `backends_file` moves off vLLM's defaults. A
/// test checks this set against that file.
pub const SSENGINE_PREFILL_KERNELS: Glm53FlashPrefillKernels = Glm53FlashPrefillKernels {
    kda_chunk_prefill: &["flashinfer_cute_persistent"],
    kda_conv_prefill: &["dao_channellast"],
    mhc_post_pre: &["deepgemm_mega_nonshifted"],
    // The faster per launch; a launch packing several requests runs on vLLM
    // only, which takes row starts.
    dsa_topk_prefill: &["deep_select", "vllm_cuda"],
};

/// Which attention and FFN a layer group carries, and how it opens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AttnKind {
    Kda,
    Dsa,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FfnKind {
    Dense,
    Moe,
}

/// A run of layers with one identical sublayer shape, folded by `Scale{n}`.
#[derive(Clone, Debug)]
pub struct Glm53FlashLayerGroup {
    pub label: String,
    pub layers: Vec<u32>,
    pub(crate) attn: AttnKind,
    pub(crate) ffn: FfnKind,
    /// Only layer 0 opens with a standalone mHC pre.
    pub(crate) opens_stream: bool,
}

/// The ordered layer groups of a model config. Layers with the same attention
/// kind, FFN kind, and opening boundary fold into one group.
pub(crate) fn layer_groups(model: &Glm53FlashModelCfg) -> Vec<Glm53FlashLayerGroup> {
    let mut groups: Vec<Glm53FlashLayerGroup> = Vec::new();
    for layer in 0..model.num_layers {
        let attn = if model.is_kda(layer) {
            AttnKind::Kda
        } else {
            AttnKind::Dsa
        };
        let ffn = if model.is_dense(layer) {
            FfnKind::Dense
        } else {
            FfnKind::Moe
        };
        let opens_stream = layer == 0;
        if let Some(group) = groups
            .iter_mut()
            .find(|g| g.attn == attn && g.ffn == ffn && g.opens_stream == opens_stream)
        {
            group.layers.push(layer);
            continue;
        }
        let label = format!(
            "{}{}_{}",
            if opens_stream { "first_" } else { "" },
            match attn {
                AttnKind::Kda => "kda",
                AttnKind::Dsa => "dsa",
            },
            match ffn {
                FfnKind::Dense => "dense",
                FfnKind::Moe => "moe",
            }
        );
        groups.push(Glm53FlashLayerGroup {
            label,
            layers: vec![layer],
            attn,
            ffn,
            opens_stream,
        });
    }
    groups
}

/// Every configuration the model is built from.
#[derive(Clone, Debug)]
pub struct Glm53FlashVllmConfigs {
    pub model: Glm53FlashModelCfg,
    pub parallel: Glm53FlashVllmParallel,
    pub groups: Vec<Glm53FlashLayerGroup>,
    pub kda: Glm53KdaAttnLocalWorkletConfig,
    pub dsa: Glm53DsaAttnLocalWorkletConfig,
    pub dense_ffn: Glm53MlpLocalWorkletConfig,
    pub shared_expert: Glm53MlpLocalWorkletConfig,
    pub router: Glm53MoeRouterLocalWorkletConfig,
    /// One per EP rank, ranked by routed workload; a single config under MoE
    /// TP, where every rank runs the same slice of every expert.
    pub routed: Vec<Glm53RoutedMoeLocalWorkletConfig>,
    pub embedding: ElementwiseKernelConfig,
    pub hc_expand: ElementwiseKernelConfig,
    /// The first pre and the last post (TileLang only).
    pub mhc: MhcRmsNormKernelConfig,
    /// Every fused post/pre boundary (`*_mhc_post_pre` roles), the ones a
    /// `backends` override may move to `deepgemm_mega_nonshifted`.
    pub mhc_fused: MhcRmsNormKernelConfig,
    pub all_reduce: AllReduceFusionKernelConfig,
    /// The all-reduce vLLM falls back to above FlashInfer's workspace cap.
    pub large_all_reduce: AllReduceKernelConfig,
    /// Routed-input copy ahead of routing, and the shared + routed combine.
    /// The FP32 scale transpose between the routed input quant and the FP8
    /// fused MoE: `[rows, hidden / 128]` to `[hidden / 128, rows]`
    /// (`trtllm_fp8_moe.py:474`, vLLM 3f667d7eb). The NVFP4 path has none.
    pub routed_scale_transpose: Option<ElementwiseKernelConfig>,
    pub moe_combine_glue: ElementwiseKernelConfig,
    pub hc_contract_mean: ElementwiseKernelConfig,
    pub final_norm: RmsNormKernelConfig,
    pub lm_head: SingleGemmKernelConfig,
    /// vLLM gathers the vocab shards on every rank
    /// (`cuda_communicator.py`, `all_gather`, 5629b2614): an NCCL all-gather
    /// priced as an all-reduce of half the gathered bytes, then a strided copy
    /// into row-major logits (`movedim(..).reshape(..)`), absent at one row.
    pub logits_all_gather: AllReduceKernelConfig,
    pub logits_layout_copy: ElementwiseKernelConfig,
}

pub fn build_configs(
    model: &Glm53FlashModelCfg,
    parallel: &Glm53FlashVllmParallel,
    demand: &ExpertDemand,
) -> std::result::Result<Glm53FlashVllmConfigs, BuildError> {
    let tp = u32::from(parallel.tp_size);
    // TP1 has no TP boundary: it is the one-GPU pipeline stage or DP rank,
    // which builds its layers without the all-reduces. `build`, which always
    // builds them, refuses TP1 itself.
    if tp > 1 {
        refuse_unfused_all_reduce(parallel)?;
    }
    let divide = |what: &str, value: u32| -> std::result::Result<u32, BuildError> {
        if tp == 0 || value % tp != 0 {
            return Err(fit_failed(format!("{what} {value} must divide by TP {tp}")));
        }
        Ok(value / tp)
    };
    let gpu = parallel.gpu_name.clone();
    let hidden_bytes = model.hidden * ACTIVATION_DTYPE.size_bytes();
    let stream_bytes = model.hc_mult * hidden_bytes;
    let ew = |input: u32, output: u32| ElementwiseKernelConfig {
        backends: ELEMENTWISE_BACKENDS.to_vec(),
        gpu_name: gpu.clone(),
        input_bytes_per_token: input.into(),
        output_bytes_per_token: output.into(),
    };
    let mlp = |intermediate: u32, precision: Glm53WeightPrecision| {
        let (quant_backends, gemm_backends) = match precision {
            Glm53WeightPrecision::Bf16 => (Vec::new(), BF16_GEMM_BACKENDS),
            Glm53WeightPrecision::Fp8Block => (FP8_QUANT_BACKENDS.to_vec(), FP8_GEMM_BACKENDS),
            Glm53WeightPrecision::Nvfp4 => (NVFP4_QUANT_BACKENDS.to_vec(), NVFP4_GEMM_BACKENDS),
        };
        Glm53MlpLocalWorkletConfig {
            hidden: model.hidden.into(),
            intermediate: intermediate.into(),
            precision,
            activation_dtype: ACTIVATION_DTYPE,
            gpu_name: gpu.clone(),
            quant_backends,
            gemm_backends: gemm_backends.to_vec(),
            elementwise_backends: ELEMENTWISE_BACKENDS.to_vec(),
        }
    };
    // (dense FFN, shared expert, routed experts) as the checkpoint stores them.
    let (dense_precision, shared_precision, routed_precision) = match model.quant {
        Glm53FlashQuant::Fp8Block => (
            Glm53WeightPrecision::Fp8Block,
            Glm53WeightPrecision::Fp8Block,
            Glm53WeightPrecision::Fp8Block,
        ),
        Glm53FlashQuant::Nvfp4 => (
            Glm53WeightPrecision::Nvfp4,
            Glm53WeightPrecision::Bf16,
            Glm53WeightPrecision::Nvfp4,
        ),
    };
    let (routed_quant_backends, routed_moe_backends) = match model.quant {
        Glm53FlashQuant::Fp8Block => (FP8_QUANT_BACKENDS, FUSED_MOE_BACKENDS),
        Glm53FlashQuant::Nvfp4 => (NVFP4_QUANT_BACKENDS, NVFP4_FUSED_MOE_BACKENDS),
    };
    if model.index_topk + model.index_kpool - 1 > SELECTED_K {
        return Err(fit_failed(
            "pooled indexer window exceeds the 2176-wide page table",
        ));
    }
    let (ep_size, routed_intermediate) = if parallel.enable_expert_parallel {
        divide("n_routed_experts", model.n_routed_experts)?;
        (parallel.tp_size, model.moe_intermediate_size)
    } else {
        (
            1,
            divide("moe_intermediate_size", model.moe_intermediate_size)?,
        )
    };
    let routed_template = Glm53RoutedMoeLocalWorkletConfig {
        hidden: model.hidden.into(),
        moe_intermediate: routed_intermediate.into(),
        num_experts: model.n_routed_experts.into(),
        ep_size,
        top_k: model.num_experts_per_tok,
        n_group: model.n_group,
        topk_group: model.topk_group,
        routed_scaling_numerator: model.routed_scaling.0,
        routed_scaling_denominator: model.routed_scaling.1,
        precision: routed_precision,
        routing_method: ROUTING_METHOD.to_string(),
        activation_dtype: ACTIVATION_DTYPE,
        gpu_name: gpu.clone(),
        quant_backends: routed_quant_backends.to_vec(),
        fused_moe_backends: routed_moe_backends.to_vec(),
        expert_demand: demand.clone(),
        folded_rank_position: 0,
    };
    let mhc = MhcRmsNormKernelConfig {
        backends: MHC_BACKENDS.to_vec(),
        gpu_name: gpu.clone(),
        hidden_size: model.hidden.into(),
        hc_mult: model.hc_mult,
        hidden_dtype: ACTIVATION_DTYPE,
    };
    Ok(Glm53FlashVllmConfigs {
        groups: layer_groups(model),
        kda: Glm53KdaAttnLocalWorkletConfig {
            hidden: model.hidden.into(),
            num_heads: divide("KDA heads", model.kda_num_heads)?.into(),
            head_dim: model.kda_head_dim.into(),
            gate_rank: model.kda_head_dim,
            conv_kernel_size: model.short_conv_kernel_size.into(),
            activation_dtype: ACTIVATION_DTYPE,
            gpu_name: gpu.clone(),
            bf16_gemm_backends: BF16_GEMM_BACKENDS.to_vec(),
            in_out_proj_backends: BF16_GEMM_BACKENDS.to_vec(),
            conv_prefill_backends: CONV_PREFILL_BACKENDS.to_vec(),
            conv_decode_backends: CONV_DECODE_BACKENDS.to_vec(),
            core_backends: KDA_BACKENDS.to_vec(),
            chunk_prefill_backends: KDA_PREFILL_BACKENDS.to_vec(),
            elementwise_backends: ELEMENTWISE_BACKENDS.to_vec(),
            conv_verify_backends: RECOVERSSM_CUTE_BACKENDS.to_vec(),
            commit_backends: RECOVERSSM_CUTE_BACKENDS.to_vec(),
            ssm_state_dtype: DType::Fp32,
            decode_query_len: 1,
            spec_verify: crate::worklet::KdaSpecVerify::Recoverssm,
            merge_gate_b: false,
            strided_qkv: !parallel.kernel_path.kda_qkv_copies,
        },
        dsa: Glm53DsaAttnLocalWorkletConfig {
            hidden: model.hidden.into(),
            num_heads: divide("attention heads", model.num_attention_heads)?.into(),
            q_lora_rank: model.q_lora_rank.into(),
            kv_lora_rank: model.kv_lora_rank.into(),
            qk_nope_head_dim: model.qk_nope_head_dim.into(),
            v_head_dim: model.v_head_dim.into(),
            index_num_heads: model.index_n_heads.into(),
            index_head_dim: model.index_head_dim.into(),
            index_topk: model.index_topk,
            index_kpool: model.index_kpool,
            selected_k: SELECTED_K,
            max_model_len: parallel.max_model_len,
            cache_block_size: CACHE_BLOCK_SIZE,
            rms_eps: model.rms_norm_eps,
            gpu_name: gpu.clone(),
            bf16_gemm_backends: BF16_GEMM_BACKENDS.to_vec(),
            fp32_gemm_backends: FP32_GEMM_BACKENDS.to_vec(),
            qkv_norm_backends: QKV_NORM_BACKENDS.to_vec(),
            mla_bmm_q_absorb_backends: Q_ABSORB_BACKENDS.to_vec(),
            mla_bmm_v_up_backends: V_UP_BACKENDS.to_vec(),
            mqa_logits_backends: MQA_LOGITS_BACKENDS.to_vec(),
            topk_backends: TOPK_BACKENDS.to_vec(),
            cooperative_topk_backends: Vec::new(),
            mqa_logits_prefill_backends: MQA_LOGITS_PREFILL_BACKENDS.to_vec(),
            topk_prefill_backends: TOPK_PREFILL_BACKENDS.to_vec(),
            sparse_attention_backends: SPARSE_ATTN_BACKENDS.to_vec(),
            mla_cache_append_backends: MLA_APPEND_BACKENDS.to_vec(),
            index_remap_backends: INDEX_REMAP_BACKENDS.to_vec(),
            hadamard_quant_backends: HADAMARD_QUANT_BACKENDS.to_vec(),
            static_quant_backends: STATIC_QUANT_BACKENDS.to_vec(),
            pooled_index_update_backends: POOLED_INDEX_UPDATE_BACKENDS.to_vec(),
            elementwise_backends: ELEMENTWISE_BACKENDS.to_vec(),
            fork_glue_backends: EAGER_TORCH_BACKENDS.to_vec(),
            mla_layout_copies: parallel.kernel_path.mla_layout_copies,
            indexer_max_logits_bytes: u64::from(parallel.kernel_path.indexer_max_logits_mb)
                * 1024
                * 1024,
            decode_next_n: 1,
            decode_indexer: Default::default(),
            glue: DsaGlue::ForkLaunchList,
            front: Default::default(),
        },
        dense_ffn: mlp(
            divide("intermediate_size", model.intermediate_size)?,
            dense_precision,
        ),
        shared_expert: mlp(
            divide(
                "shared expert intermediate",
                model.moe_intermediate_size * model.n_shared_experts,
            )?,
            shared_precision,
        ),
        router: Glm53MoeRouterLocalWorkletConfig {
            hidden: model.hidden.into(),
            num_experts: model.n_routed_experts.into(),
            activation_dtype: ACTIVATION_DTYPE,
            gpu_name: gpu.clone(),
            gemm_backends: ROUTER_GEMM_BACKENDS.to_vec(),
        },
        routed: Glm53RoutedMoeLocalWorkletConfig::split_for_ep(routed_template, demand.clone()),
        // Row gather: reads and writes one hidden row per token.
        embedding: ew(hidden_bytes, hidden_bytes),
        hc_expand: ew(hidden_bytes, stream_bytes),
        mhc: mhc.clone(),
        mhc_fused: mhc,
        all_reduce: AllReduceFusionKernelConfig {
            backends: ALL_REDUCE_BACKENDS.to_vec(),
            gpu_name: gpu.clone(),
            num_gpus: tp,
            hidden_dim: model.hidden,
            dtype: ACTIVATION_DTYPE,
            fabric: Fabric::Nvlink,
            fused_token_limit: None,
        },
        large_all_reduce: AllReduceKernelConfig {
            backends: LARGE_ALL_REDUCE_BACKENDS.to_vec(),
            gpu_name: gpu.clone(),
            num_gpus: tp,
            fabric: Fabric::Nvlink,
        },
        routed_scale_transpose: matches!(model.quant, Glm53FlashQuant::Fp8Block).then(|| {
            let scale_bytes = model.hidden / FP8_QUANT_GROUP_SIZE * DType::Fp32.size_bytes();
            ElementwiseKernelConfig {
                backends: SCALE_TRANSPOSE_BACKENDS.to_vec(),
                ..ew(scale_bytes, scale_bytes)
            }
        }),
        moe_combine_glue: ew(2 * hidden_bytes, hidden_bytes),
        hc_contract_mean: ew(stream_bytes, hidden_bytes),
        final_norm: RmsNormKernelConfig {
            backends: RMS_NORM_BACKENDS.to_vec(),
            gpu_name: gpu.clone(),
            hidden: model.hidden.into(),
            dtype: ACTIVATION_DTYPE,
        },
        lm_head: SingleGemmKernelConfig {
            backends: BF16_GEMM_BACKENDS.to_vec(),
            gpu_name: gpu,
            n: Dim::param("vocab_per_rank", divide("vocab_size", model.vocab_size)?),
            k: model.hidden.into(),
            dtype: ACTIVATION_DTYPE,
        },
        logits_all_gather: AllReduceKernelConfig {
            backends: LARGE_ALL_REDUCE_BACKENDS.to_vec(),
            gpu_name: parallel.gpu_name.clone(),
            num_gpus: tp,
            fabric: Fabric::Nvlink,
        },
        logits_layout_copy: ElementwiseKernelConfig {
            backends: STRIDED_COPY_BACKENDS.to_vec(),
            gpu_name: parallel.gpu_name.clone(),
            input_bytes_per_token: LOGITS_COPY_PRICED_ROW_BYTES.into(),
            output_bytes_per_token: LOGITS_COPY_PRICED_ROW_BYTES.into(),
        },
        model: model.clone(),
        parallel: parallel.clone(),
    })
}

#[derive(Clone, Debug)]
pub struct Glm53FlashVllmResolved {
    pub raw_cfg: Glm53FlashVllmConfigs,
    pub kda: Glm53KdaAttnLocalWorkletResolved,
    pub dsa: Glm53DsaAttnLocalWorkletResolved,
    pub dense_ffn: Glm53MlpLocalWorkletResolved,
    pub shared_expert: Glm53MlpLocalWorkletResolved,
    pub routed: Vec<Glm53RoutedMoeLocalWorkletResolved>,
}

pub fn resolve_configs(cfgs: &Glm53FlashVllmConfigs) -> Glm53FlashVllmResolved {
    Glm53FlashVllmResolved {
        kda: Glm53KdaAttnLocalWorklet::resolve_config(&cfgs.kda),
        dsa: Glm53DsaAttnLocalWorklet::resolve_config(&cfgs.dsa),
        dense_ffn: Glm53MlpLocalWorklet::resolve_config(&cfgs.dense_ffn),
        shared_expert: Glm53MlpLocalWorklet::resolve_config(&cfgs.shared_expert),
        routed: cfgs
            .routed
            .iter()
            .map(Glm53RoutedMoeLocalWorklet::resolve_config)
            .collect(),
        raw_cfg: cfgs.clone(),
    }
}

pub(crate) enum Boundary {
    Pre(Op<MhcPreRmsNormKernel>),
    Fused(Op<MhcFusedPostPreRmsNormKernel>),
}

impl Boundary {
    pub(crate) fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        match self {
            Self::Pre(op) => op.compile(builder),
            Self::Fused(op) => op.compile(builder),
        }
    }

    pub(crate) fn eval(&self, num_tokens: u32, ev: &mut Evaluator) {
        let input = MhcRmsNormKernelInput { num_tokens };
        match self {
            Self::Pre(op) => push(op, input, ev),
            Self::Fused(op) => push(op, input, ev),
        }
    }
}

enum Attention {
    Kda(Glm53KdaAttnLocalWorklet),
    Dsa(Glm53DsaAttnLocalWorklet),
}

struct MoeBlock {
    name: String,
    router: Glm53MoeRouterLocalWorklet,
    /// The routed experts compute the gate again from the same input.
    gate_recompute: Op<GemmFp32OutputKernel>,
    /// `None` for NVFP4 routed experts.
    scale_transpose: Option<Op<ElementwiseKernel>>,
    shared_expert: Glm53MlpLocalWorklet,
    routed: Vec<Glm53RoutedMoeLocalWorklet>,
    combine_glue: Op<ElementwiseKernel>,
}

impl MoeBlock {
    /// Router, then per EP rank: that rank's shared expert concurrent with its
    /// routed branch (a contended `Max`), plus serial copies of both for
    /// batches too large for the aux stream. One of the two pairs is filled
    /// per iteration; INV-1 fixes the shape. The routed branch is the gate
    /// recompute, the routed slice and the scale transpose, which launches
    /// between the slice's quant and its fused call; the order inside a `Sum`
    /// does not change the cost.
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        let ep = self.routed.len();
        let router = self.router.compile(builder);
        let ranks = self
            .routed
            .iter()
            .map(|routed| {
                let concurrent_shared = self.shared_expert.compile(builder);
                let concurrent_routed = self.compile_routed_branch(routed, builder);
                CostNode::Sum(vec![
                    CostNode::Parallel {
                        overlap: SHARED_EXPERTS_STREAM_OVERLAP,
                        children: vec![concurrent_shared, concurrent_routed],
                    },
                    self.shared_expert.compile(builder),
                    self.compile_routed_branch(routed, builder),
                ])
            })
            .collect();
        let combine_glue = self.combine_glue.compile(builder);
        CostNode::Labeled {
            label: format!(
                "{} (MoE) [EP{ep} ranked ranks; shared expert overlaps routed at T<={}]",
                self.name, SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD
            ),
            child: Box::new(CostNode::Sum(vec![
                router,
                CostNode::Labeled {
                    label: format!("{}.ep_ranks (max over EP ranks)", self.name),
                    child: Box::new(CostNode::Max {
                        overlap: 1.0,
                        children: ranks,
                    }),
                },
                combine_glue,
            ])),
        }
    }

    fn compile_routed_branch(
        &self,
        routed: &Glm53RoutedMoeLocalWorklet,
        builder: &mut CostTreeBuilder,
    ) -> CostNode {
        let mut leaves = vec![
            self.gate_recompute.compile(builder),
            routed.compile(builder),
        ];
        leaves.extend(self.scale_transpose.as_ref().map(|op| op.compile(builder)));
        CostNode::Sum(leaves)
    }

    /// Zero `num_tokens` pushes zeros.
    fn eval_routed_branch(
        &self,
        routed: &Glm53RoutedMoeLocalWorklet,
        num_tokens: u32,
        ev: &mut Evaluator,
    ) {
        let zero = num_tokens == 0;
        let gate = GemmFp32OutputKernelInput { m: num_tokens };
        push_or_zero(&self.gate_recompute, gate, zero, ev);
        routed.eval(&Glm53RoutedMoeLocalWorkletInput { num_tokens }, ev);
        if let Some(transpose) = &self.scale_transpose {
            push_or_zero(transpose, ElementwiseKernelInput { num_tokens }, zero, ev);
        }
    }

    fn eval(&self, num_tokens: u32, ev: &mut Evaluator) {
        let overlapped = num_tokens <= SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD;
        self.router
            .eval(&Glm53MoeRouterLocalWorkletInput { num_tokens }, ev);
        let shared = Glm53MlpLocalWorkletInput { num_tokens };
        // Zero tokens pushes zeros: exactly one of the two copies runs.
        let (concurrent_tokens, serial_tokens) = if overlapped {
            (num_tokens, 0)
        } else {
            (0, num_tokens)
        };
        for routed in &self.routed {
            self.shared_expert.eval_or_zero(&shared, !overlapped, ev);
            self.eval_routed_branch(routed, concurrent_tokens, ev);
            self.shared_expert.eval_or_zero(&shared, overlapped, ev);
            self.eval_routed_branch(routed, serial_tokens, ev);
        }
        push(
            &self.combine_glue,
            ElementwiseKernelInput { num_tokens },
            ev,
        );
    }
}

enum Ffn {
    Dense(Glm53MlpLocalWorklet),
    Moe(MoeBlock),
}

/// One TP all-reduce boundary. vLLM's `CudaCommunicator.all_reduce` takes
/// FlashInfer while the `[tokens, hidden]` input fits its workspace
/// (`should_use_fi_ar`, `flashinfer_all_reduce.py:441-450`; 32 MiB at TP4 and
/// 1 MiB at TP8 on SM100, `allreduce_rms_fusion.py:104-116`) and a different
/// all-reduce above it (`cuda_communicator.py:305-370`): custom AR stops at
/// 2 MiB / 1 MiB on SM100 (`all_reduce_utils.py:38-43`), so at TP4 that is
/// pynccl, and at TP8 torch symmetric memory up to 128 MiB, for which the
/// measured NCCL curve stands in. Both slots are compiled and the inactive one
/// is pushed as zero, so the slot layout does not depend on the batch.
struct TpAllReduce {
    fused: Op<AllReduceFusionKernel>,
    large: Op<AllReduceKernel>,
    max_fused_tokens: u32,
    bytes_per_token: u64,
}

impl TpAllReduce {
    fn build(
        prefix: &str,
        suffix: &str,
        cfg: &Glm53FlashVllmConfigs,
        bridge: &PerfApiBridge,
    ) -> std::result::Result<Self, BuildError> {
        Ok(Self {
            fused: atomic(
                prefix,
                suffix,
                cfg.all_reduce.clone(),
                AllReduceFusionKernel::build,
                bridge,
            )?,
            large: atomic(
                prefix,
                &format!("{suffix}_large"),
                cfg.large_all_reduce.clone(),
                AllReduceKernel::build,
                bridge,
            )?,
            max_fused_tokens: AllReduceFusionSpec::max_fused_tokens(&cfg.all_reduce),
            bytes_per_token: u64::from(cfg.all_reduce.hidden_dim)
                * u64::from(cfg.all_reduce.dtype.size_bytes()),
        })
    }

    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        CostNode::Sum(vec![
            self.fused.compile(builder),
            self.large.compile(builder),
        ])
    }

    fn eval(&self, tokens: u32, ev: &mut Evaluator) {
        let fused_input = AllReduceFusionKernelInput { num_tokens: tokens };
        let large_input = AllReduceKernelInput {
            message_size_bytes: u64::from(tokens) * self.bytes_per_token,
        };
        if tokens <= self.max_fused_tokens {
            push(&self.fused, fused_input, ev);
            ev.push(LeafMetrics::ZERO, || large_input.into());
        } else {
            ev.push(LeafMetrics::ZERO, || fused_input.into());
            push(&self.large, large_input, ev);
        }
    }
}

/// One built layer group: the leaves of a single layer of its shape. The
/// `Scale` over its layer count is the caller's, so a pipeline stage can fold
/// the same built group over only the layers it owns.
pub(crate) struct LayerGroup {
    label: String,
    layers: Vec<u32>,
    attn_boundary: Boundary,
    attn: Attention,
    /// `None` on one GPU: a TP1 sublayer reduces nothing.
    attn_all_reduce: Option<TpAllReduce>,
    ffn_boundary: Op<MhcFusedPostPreRmsNormKernel>,
    ffn: Ffn,
    ffn_all_reduce: Option<TpAllReduce>,
}

impl LayerGroup {
    pub(crate) fn label(&self) -> &str {
        &self.label
    }

    /// Every model layer of this shape, in layer order.
    pub(crate) fn layers(&self) -> &[u32] {
        &self.layers
    }

    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        CostNode::Labeled {
            label: format!("{} layers {:?}", self.label, self.layers),
            child: Box::new(CostNode::Scale {
                n: self.layers.len() as u32,
                child: Box::new(self.compile_layer(builder)),
            }),
        }
    }

    /// One layer's leaves, unscaled.
    pub(crate) fn compile_layer(&self, builder: &mut CostTreeBuilder) -> CostNode {
        // Compile in eval push order (INV-2): the boundary's leaf precedes
        // the attention leaves.
        let mut children = vec![
            self.attn_boundary.compile(builder),
            match &self.attn {
                Attention::Kda(worklet) => worklet.compile(builder),
                Attention::Dsa(worklet) => worklet.compile(builder),
            },
        ];
        children.extend(self.attn_all_reduce.as_ref().map(|op| op.compile(builder)));
        children.push(self.ffn_boundary.compile(builder));
        children.push(match &self.ffn {
            Ffn::Dense(worklet) => worklet.compile(builder),
            Ffn::Moe(block) => block.compile(builder),
        });
        children.extend(self.ffn_all_reduce.as_ref().map(|op| op.compile(builder)));
        CostNode::Sum(children)
    }

    /// `tokens` is the graph-padded row count every kernel outside the
    /// attention graph break runs on; attention reads the real rows in `batch`.
    pub(crate) fn eval(&self, batch: &NormalizedBatch, tokens: u32, ev: &mut Evaluator) {
        self.attn_boundary.eval(tokens, ev);
        match &self.attn {
            Attention::Kda(worklet) => worklet.eval(&batch.kda, ev),
            Attention::Dsa(worklet) => worklet.eval(&batch.dsa, ev),
        }
        if let Some(all_reduce) = &self.attn_all_reduce {
            all_reduce.eval(tokens, ev);
        }
        push(
            &self.ffn_boundary,
            MhcRmsNormKernelInput { num_tokens: tokens },
            ev,
        );
        match &self.ffn {
            Ffn::Dense(worklet) => {
                worklet.eval(&Glm53MlpLocalWorkletInput { num_tokens: tokens }, ev)
            }
            Ffn::Moe(block) => block.eval(tokens, ev),
        }
        if let Some(all_reduce) = &self.ffn_all_reduce {
            all_reduce.eval(tokens, ev);
        }
    }
}

/// Build one layer group's leaves, named `{name}.{group label}.*`.
/// `all_reduce` adds the TP all-reduce that closes each sublayer.
pub(crate) fn build_layer_group(
    name: &str,
    group: &Glm53FlashLayerGroup,
    resolved: &Glm53FlashVllmResolved,
    all_reduce: bool,
    bridge: &PerfApiBridge,
) -> std::result::Result<LayerGroup, BuildError> {
    let cfg = &resolved.raw_cfg;
    let prefix = format!("{name}.{}", group.label);
    let p = prefix.as_str();
    let attn_boundary = if group.opens_stream {
        Boundary::Pre(atomic(
            p,
            "attn_mhc_pre",
            cfg.mhc.clone(),
            MhcPreRmsNormKernel::build,
            bridge,
        )?)
    } else {
        Boundary::Fused(atomic(
            p,
            "attn_mhc_post_pre",
            cfg.mhc_fused.clone(),
            MhcFusedPostPreRmsNormKernel::build,
            bridge,
        )?)
    };
    let attn = match group.attn {
        AttnKind::Kda => Attention::Kda(Glm53KdaAttnLocalWorklet::build(
            format!("{p}.kda"),
            resolved.kda.clone(),
            bridge,
        )?),
        AttnKind::Dsa => Attention::Dsa(Glm53DsaAttnLocalWorklet::build(
            format!("{p}.dsa"),
            resolved.dsa.clone(),
            bridge,
        )?),
    };
    let ffn = match group.ffn {
        FfnKind::Dense => Ffn::Dense(Glm53MlpLocalWorklet::build(
            format!("{p}.dense_ffn"),
            resolved.dense_ffn.clone(),
            bridge,
        )?),
        FfnKind::Moe => {
            let moe = format!("{p}.moe");
            let m = moe.as_str();
            Ffn::Moe(MoeBlock {
                router: Glm53MoeRouterLocalWorklet::build(
                    format!("{m}.router"),
                    Glm53MoeRouterLocalWorklet::resolve_config(&cfg.router),
                    true,
                    bridge,
                )?,
                gate_recompute: atomic(
                    m,
                    "router.gate_recompute",
                    Glm53MoeRouterLocalWorklet::resolve_config(&cfg.router),
                    GemmFp32OutputKernel::build,
                    bridge,
                )?,
                scale_transpose: cfg
                    .routed_scale_transpose
                    .clone()
                    .map(|transpose| {
                        atomic(
                            m,
                            "routed_scale_transpose",
                            transpose,
                            ElementwiseKernel::build,
                            bridge,
                        )
                    })
                    .transpose()?,
                shared_expert: Glm53MlpLocalWorklet::build(
                    format!("{m}.shared_expert"),
                    resolved.shared_expert.clone(),
                    bridge,
                )?,
                routed: resolved
                    .routed
                    .iter()
                    .enumerate()
                    .map(|(rank, routed)| {
                        Glm53RoutedMoeLocalWorklet::build(
                            format!("{m}.routed_rank{rank}"),
                            routed.clone(),
                            bridge,
                        )
                    })
                    .collect::<std::result::Result<_, _>>()?,
                combine_glue: atomic(
                    m,
                    "combine_glue",
                    cfg.moe_combine_glue.clone(),
                    ElementwiseKernel::build,
                    bridge,
                )?,
                name: moe,
            })
        }
    };
    let reduce = |suffix: &str| {
        all_reduce
            .then(|| TpAllReduce::build(p, suffix, cfg, bridge))
            .transpose()
    };
    Ok(LayerGroup {
        label: group.label.clone(),
        layers: group.layers.clone(),
        attn_boundary,
        attn,
        attn_all_reduce: reduce("attn_all_reduce")?,
        ffn_boundary: atomic(
            p,
            "ffn_mhc_post_pre",
            cfg.mhc_fused.clone(),
            MhcFusedPostPreRmsNormKernel::build,
            bridge,
        )?,
        ffn,
        ffn_all_reduce: reduce("ffn_all_reduce")?,
    })
}

pub struct Glm53FlashVllmModel {
    /// The weights it keeps, set by the builder that knows the model config.
    pub weights: Option<WeightLayout>,
    pub name: String,
    pub tp_size: u16,
    pub enable_expert_parallel: bool,
    pub max_model_len: u32,
    /// Sorted, deduplicated capture sizes (see `Glm53FlashVllmParallel`).
    cudagraph_capture_sizes: Vec<u32>,
    embedding: Op<ElementwiseKernel>,
    embedding_all_reduce: TpAllReduce,
    hc_expand: Op<ElementwiseKernel>,
    groups: Vec<LayerGroup>,
    terminal_post: MhcTerminalPostOp,
    hc_contract_mean: Op<ElementwiseKernel>,
    final_norm: Op<RmsNormKernel>,
    lm_head: Op<SingleGemmKernel>,
    logits_all_gather: Op<AllReduceKernel>,
    logits_layout_copy: Op<ElementwiseKernel>,
    /// One row of gathered logits.
    logits_row_bytes: u64,
    kv_cache_layout: KvCacheLayout,
    cost_flat: Vec<FlatCostNode>,
    n_slots: usize,
}

pub fn build(
    name: String,
    resolved: Glm53FlashVllmResolved,
    bridge: &PerfApiBridge,
) -> std::result::Result<Glm53FlashVllmModel, BuildError> {
    let cfg = &resolved.raw_cfg;
    refuse_unfused_all_reduce(&cfg.parallel)?;
    let n = name.as_str();
    let groups = cfg
        .groups
        .iter()
        .map(|group| build_layer_group(n, group, &resolved, true, bridge))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let model_cfg = &cfg.model;
    let dsa_layers = model_cfg.num_dsa_layers();
    let kda_layers = model_cfg.kda_layers.len() as u32;
    let kda_state_bytes = kda_layer_state_bytes_per_request(&resolved);
    let kv_cache_layout = hybrid_kv_cache_layout(
        model_cfg,
        kda_state_bytes,
        kda_layer_state_precision(&resolved),
        dsa_layers,
        kda_layers,
        kda_layers.div_ceil(dsa_layers.max(1)),
        resolved.kda.state_pages_per_request,
        hybrid_block_tokens(kda_state_bytes, u64::from(model_cfg.kv_lora_rank)),
        cfg.parallel.tp_size,
    );
    let mut model = Glm53FlashVllmModel {
        weights: None,
        embedding: atomic(
            n,
            "embedding",
            cfg.embedding.clone(),
            ElementwiseKernel::build,
            bridge,
        )?,
        embedding_all_reduce: TpAllReduce::build(n, "embedding_all_reduce", cfg, bridge)?,
        hc_expand: atomic(
            n,
            "hc_expand",
            cfg.hc_expand.clone(),
            ElementwiseKernel::build,
            bridge,
        )?,
        groups,
        terminal_post: MhcTerminalPostOp::build(
            format!("{n}.final_mhc_post"),
            MhcTerminalPostConfig {
                mhc: cfg.mhc.clone(),
                pre_backends: MHC_BACKENDS.to_vec(),
                fused_backends: MHC_BACKENDS.to_vec(),
            },
            bridge,
        )?,
        hc_contract_mean: atomic(
            n,
            "hc_contract_mean",
            cfg.hc_contract_mean.clone(),
            ElementwiseKernel::build,
            bridge,
        )?,
        final_norm: atomic(
            n,
            "final_norm",
            cfg.final_norm.clone(),
            RmsNormKernel::build,
            bridge,
        )?,
        lm_head: atomic(
            n,
            "lm_head",
            cfg.lm_head.clone(),
            SingleGemmKernel::build,
            bridge,
        )?,
        logits_all_gather: atomic(
            n,
            "logits_all_gather",
            cfg.logits_all_gather.clone(),
            AllReduceKernel::build,
            bridge,
        )?,
        logits_layout_copy: atomic(
            n,
            "logits_layout_copy",
            cfg.logits_layout_copy.clone(),
            ElementwiseKernel::build,
            bridge,
        )?,
        logits_row_bytes: u64::from(cfg.model.vocab_size)
            * u64::from(ACTIVATION_DTYPE.size_bytes()),
        tp_size: cfg.parallel.tp_size,
        enable_expert_parallel: cfg.parallel.enable_expert_parallel,
        max_model_len: cfg.parallel.max_model_len,
        cudagraph_capture_sizes: {
            let mut sizes = cfg.parallel.cudagraph_capture_sizes.clone();
            sizes.sort_unstable();
            sizes.dedup();
            sizes
        },
        kv_cache_layout,
        cost_flat: Vec::new(),
        n_slots: 0,
        name,
    };
    let tree = model.cost_tree();
    model.cost_flat = tree.flatten();
    model.n_slots = tree.n_slots();
    Ok(model)
}

/// One request's cache over an attention TP group of `attn_tp` ranks for
/// `dsa_layers` DSA and `kda_layers` KDA layers, as vLLM's GLM-5.3 hybrid
/// manager allocates it (`kv_cache_utils.py` `_get_kv_cache_groups_glm5_next`).
/// `kda_state_bytes_per_layer` and the block are one rank's; the state is
/// stored at `kda_state_precision`.
///
/// The ranks hold the parts differently: the FP8 MLA latent, the kpool index
/// and its tail are replicated on every rank, while the KDA heads are split, so
/// the TP group keeps one copy of the KDA state (padding included).
///
/// One block id spans every DSA layer's MLA latent and kpool index pages for
/// `block_tokens` tokens, so its bytes are the DSA layers' alone. Each KDA layer
/// keeps its state in a slot of one of those blocks, padded to an MLA page, and
/// the KDA layers are dealt over `kda_groups` groups: a request holds one block
/// per group, `kda_groups` blocks however few KDA layers fill the last one, and
/// `kda_state_pages` such sets when each layer keeps that many state pages per
/// request (a per-position speculative verify keeps `1 + k`). The
/// kpool tail, the raw index keys of a pool still filling up, takes one more
/// block per request and is never reused by a prefix hit. vLLM reserves one null
/// block out of the pool.
pub(crate) fn hybrid_kv_cache_layout(
    model: &Glm53FlashModelCfg,
    kda_state_bytes_per_layer: u64,
    kda_state_precision: KvPrecision,
    dsa_layers: u32,
    kda_layers: u32,
    kda_groups: u32,
    kda_state_pages: u32,
    block_tokens: u32,
    attn_tp: u16,
) -> KvCacheLayout {
    let tp = u32::from(attn_tp);
    let dsa = u64::from(dsa_layers);
    let index_entry_bytes = u64::from(model.index_head_dim + DType::Fp32.size_bytes());
    let block_bytes = dsa
        * (u64::from(block_tokens) * u64::from(model.kv_lora_rank)
            + u64::from(block_tokens / model.index_kpool) * index_entry_bytes);
    // The tail ring holds [K, gate score] for `index_kpool` tokens in bf16.
    let tail_bytes = dsa
        * u64::from(model.index_kpool)
        * 2
        * u64::from(model.index_head_dim)
        * u64::from(DType::Bf16.size_bytes());
    let mut layout = KvCacheLayout::new()
        .with_part(
            KvCachePart::per_token(
                "mla",
                dsa * u64::from(model.kv_lora_rank),
                KvPrecision::FP8_E4M3,
            )
            .replicated(tp),
        )
        .with_part(
            KvCachePart::compressed(
                "indexer",
                model.index_kpool,
                dsa * index_entry_bytes,
                KvPrecision::block_scaled(
                    ElementType::Fp8E4m3,
                    ElementType::Fp32,
                    model.index_head_dim,
                ),
            )
            .replicated(tp),
        );
    if kda_layers > 0 {
        // One rank's slice of every KDA layer's state, times the ranks and
        // the state pages each request keeps per layer.
        let ranks = u64::from(tp);
        let pages = u64::from(kda_state_pages);
        layout = layout.with_part(
            KvCachePart::per_request(
                "kda",
                pages * ranks * u64::from(kda_layers) * kda_state_bytes_per_layer,
                kda_state_precision,
            )
            .padded_to(pages * ranks * u64::from(kda_groups) * block_bytes)
            .sharded(tp),
        );
    }
    layout
        .with_part(
            KvCachePart::per_request("kpool_tail", tail_bytes, KvPrecision::BF16)
                .padded_to(block_bytes)
                .not_prefix_reusable()
                .replicated(tp),
        )
        .with_engine(EngineOverhead {
            block_tokens: Some(block_tokens),
            fixed_device_bytes: u64::from(tp) * block_bytes,
        })
}

/// One rank's recurrent state of one KDA layer for one request: the SSM state
/// at the pool dtype, the causal-conv window, and a verify graph's RecoverSSM
/// records.
pub(crate) fn kda_layer_state_bytes_per_request(resolved: &Glm53FlashVllmResolved) -> u64 {
    u64::from(resolved.kda.ssm_state_bytes_per_request)
        + u64::from(resolved.kda.conv_state_bytes_per_request)
        + u64::from(resolved.kda.verify_cache_bytes_per_request)
}

/// How [`kda_layer_state_bytes_per_request`] is stored: the SSM state at the
/// pool dtype, the conv window at the activation dtype, and, under a
/// RecoverSSM verify, its fp32 correction and activation-dtype key/gate
/// records.
pub(crate) fn kda_layer_state_precision(resolved: &Glm53FlashVllmResolved) -> KvPrecision {
    let kda = &resolved.kda.raw_cfg;
    let activation = KvElements::of(kda.activation_dtype);
    let mut tensors = vec![
        ("ssm state", KvElements::of(kda.ssm_state_dtype)),
        ("conv window", activation),
    ];
    if resolved.kda.verify_cache_bytes_per_request > 0 {
        tensors.push(("verify correction", KvElements::plain(ElementType::Fp32)));
        tensors.push(("verify key/gate", activation));
    }
    KvPrecision::mixed(&tensors)
}

/// Whether a verify graph stores a KDA state per position, with no commit.
pub(crate) fn commitless_verify(resolved: &Glm53FlashVllmResolved) -> bool {
    let kda = &resolved.kda.raw_cfg;
    kda.decode_query_len > 1
        && kda.spec_verify == crate::worklet::KdaSpecVerify::RecurrentPerPosition
}

/// What a speculative verify's RecoverSSM commit needs from a Flash graph.
#[derive(Clone, Debug)]
pub struct KdaCommitPlan {
    /// The rank-local commit that folds the verify's records, with the
    /// backends the verify mode selects; `num_layers` is set per group.
    pub commit: KdaRecoverSSMCommitKernelConfig,
    /// KDA layers in each of vLLM's KDA KV-cache groups; one commit call
    /// covers one group.
    pub cache_group_layers: Vec<u32>,
}

/// The commit plan of a graph compiled at verify width above 1.
pub(crate) fn kda_commit_plan(resolved: &Glm53FlashVllmResolved) -> Option<KdaCommitPlan> {
    let commit = resolved.kda.recoverssm_commit.clone()?;
    let model = &resolved.raw_cfg.model;
    Some(KdaCommitPlan {
        commit,
        cache_group_layers: kda_cache_group_layers(
            model.kda_layers.len() as u32,
            model.num_dsa_layers(),
        ),
    })
}

/// vLLM's split of the KDA layers into KV-cache groups (`kv_cache_utils.py`,
/// uniform page size): the group size is the smaller layer count of the two
/// cache types, or the larger when it is under 1.5x the smaller, and group `i`
/// takes every `num_groups`-th layer from `i`. A DFlash2 draft's window layers
/// are paged as their own group and take no part. 34 KDA beside 11 DSA layers
/// make groups of 9, 9, 8 and 8.
pub(crate) fn kda_cache_group_layers(kda_layers: u32, dsa_layers: u32) -> Vec<u32> {
    let (fewer, more) = (kda_layers.min(dsa_layers), kda_layers.max(dsa_layers));
    if fewer == 0 {
        return vec![kda_layers];
    }
    let size = if 2 * more < 3 * fewer { more } else { fewer };
    let groups = kda_layers.div_ceil(size);
    (0..groups)
        .map(|i| (kda_layers - i).div_ceil(groups))
        .collect()
}

/// vLLM's hybrid attention block size (`platforms/interface.py`
/// `_align_hybrid_block_size`, prefix caching on): the smallest multiple of the
/// 128-token kernel alignment whose MLA page (`mla_bytes_per_token` per token)
/// holds one KDA layer's state page. The KDA page is then padded to it. The
/// fp8 MLA latent is not split by TP while the KDA heads are, so the block is
/// 8576 at TP1, 2176 at TP4 (the capture's "Setting attention block size to
/// 2176 tokens") and 1152 at TP8.
pub(crate) fn hybrid_block_tokens(kda_state_page_bytes: u64, mla_bytes_per_token: u64) -> u32 {
    const KERNEL_ALIGNMENT_TOKENS: u64 = 128;
    crate::arch::kv_layout::hybrid_attention_block_tokens(
        KERNEL_ALIGNMENT_TOKENS,
        kda_state_page_bytes,
        mla_bytes_per_token,
    )
}

impl Glm53FlashVllmModel {
    pub fn cost_tree(&self) -> CostTree {
        let mut builder = CostTreeBuilder::new();
        let mut children = vec![
            self.embedding.compile(&mut builder),
            self.embedding_all_reduce.compile(&mut builder),
            self.hc_expand.compile(&mut builder),
        ];
        for group in &self.groups {
            children.push(group.compile(&mut builder));
        }
        children.extend([
            self.terminal_post.compile(&mut builder),
            self.hc_contract_mean.compile(&mut builder),
            self.final_norm.compile(&mut builder),
            self.lm_head.compile(&mut builder),
            self.logits_all_gather.compile(&mut builder),
            self.logits_layout_copy.compile(&mut builder),
        ]);
        let layout = if self.enable_expert_parallel {
            format!("TP=EP{}", self.tp_size)
        } else {
            format!("TP{} with MoE TP{}", self.tp_size, self.tp_size)
        };
        let root = CostNode::Labeled {
            label: format!(
                "{} (Glm53FlashVllmModel) [{layout}; timing_context<={}]",
                self.name, self.max_model_len
            ),
            child: Box::new(CostNode::Sum(children)),
        };
        builder.finish(root)
    }

    fn eval_into(&self, input: &UnifiedArchInput, ev: &mut Evaluator) {
        let batch = normalize_input(input, self.max_model_len, &self.cudagraph_capture_sizes)
            .unwrap_or_else(|reason| panic!("invalid Glm53FlashVllmModel input: {reason}"));
        let tokens = graph_padded_tokens(&self.cudagraph_capture_sizes, batch.total_tokens);
        push(
            &self.embedding,
            ElementwiseKernelInput { num_tokens: tokens },
            ev,
        );
        self.embedding_all_reduce.eval(tokens, ev);
        push(
            &self.hc_expand,
            ElementwiseKernelInput { num_tokens: tokens },
            ev,
        );
        for group in &self.groups {
            group.eval(&batch, tokens, ev);
        }
        self.terminal_post
            .eval(&MhcTerminalPostInput { num_tokens: tokens }, ev);
        push(
            &self.hc_contract_mean,
            ElementwiseKernelInput { num_tokens: tokens },
            ev,
        );
        push(&self.final_norm, RmsNormKernelInput { m: tokens }, ev);
        push(
            &self.lm_head,
            SingleGemmKernelInput {
                m: batch.request_count,
            },
            ev,
        );
        let gathered_bytes = u64::from(batch.request_count) * self.logits_row_bytes;
        push(
            &self.logits_all_gather,
            AllReduceKernelInput {
                message_size_bytes: all_gather_as_all_reduce_bytes(gathered_bytes),
            },
            ev,
        );
        let copy = ElementwiseKernelInput {
            num_tokens: gathered_bytes.div_ceil(u64::from(LOGITS_COPY_PRICED_ROW_BYTES)) as u32,
        };
        if batch.request_count > 1 {
            push(&self.logits_layout_copy, copy, ev);
        } else {
            ev.push(LeafMetrics::ZERO, || copy.into());
        }
    }

    fn eval_checked(
        &self,
        batch: &UnifiedArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: Option<&mut Vec<SlotInput>>,
    ) -> LeafMetrics {
        slots.clear();
        slots.resize(self.n_slots, LeafMetrics::ZERO);
        let mut evaluator = match inputs {
            Some(inputs) => Evaluator::with_inputs(slots, inputs),
            None => Evaluator::new(slots),
        };
        self.eval_into(batch, &mut evaluator);
        assert_eq!(
            evaluator.filled(),
            self.n_slots,
            "eval must fill every compiled slot"
        );
        drop(evaluator);
        CostTree::aggregate(&self.cost_flat, slots, scratch)
    }
}

impl IterwiseUnifiedModel for Glm53FlashVllmModel {
    fn weight_layout(&self) -> Option<WeightLayout> {
        self.weights.clone()
    }

    fn check_input(&self, batch: &UnifiedArchInput) -> Result<(), String> {
        normalize_input(batch, self.max_model_len, &self.cudagraph_capture_sizes).map(|_| ())
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }

    /// The kpool DSA's top-k cap makes necessary work per-request in context.
    fn logs_decode_kv_lens(&self) -> bool {
        true
    }

    fn gpus_per_replica(&self) -> u16 {
        self.tp_size
    }

    fn num_attn_shards(&self) -> u16 {
        self.tp_size
    }

    fn cost_log_manifest(&self) -> CostManifest {
        self.cost_tree().manifest()
    }

    fn eval_iter(
        &self,
        batch: &UnifiedArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
    ) -> LeafMetrics {
        self.eval_checked(batch, slots, scratch, None)
    }

    fn eval_iter_with_inputs(
        &self,
        batch: &UnifiedArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>,
    ) -> LeafMetrics {
        let total = self.eval_checked(batch, slots, scratch, Some(inputs));
        assert_eq!(
            inputs.len(),
            self.n_slots,
            "slot inputs must align with compiled slots"
        );
        total
    }
}

/// The row count vLLM runs a CUDA-graph replay on: the smallest captured size
/// that holds `tokens`, or `tokens` itself above the largest (eager).
pub(crate) fn graph_padded_tokens(sorted_sizes: &[u32], tokens: u32) -> u32 {
    match sorted_sizes.binary_search(&tokens) {
        Ok(_) => tokens,
        Err(index) => sorted_sizes.get(index).copied().unwrap_or(tokens),
    }
}

/// One iteration, as every layer sees it (one TP group, no attention DP).
pub(crate) struct NormalizedBatch {
    pub(crate) total_tokens: u32,
    pub(crate) request_count: u32,
    kda: Glm53KdaAttnLocalWorkletInput,
    dsa: Glm53DsaAttnLocalWorkletInput,
}

/// The verify width both attention sublayers were configured for: 1, or
/// `k + 1` when the graph verifies a speculative chain.
pub(crate) fn verify_width(cfg: &Glm53FlashVllmConfigs) -> std::result::Result<u32, BuildError> {
    let width = cfg.dsa.decode_next_n;
    if width == 0 || cfg.kda.decode_query_len != width {
        return Err(fit_failed(format!(
            "KDA decode_query_len {} and DSA decode_next_n {width} must be one positive \
             verify width",
            cfg.kda.decode_query_len
        )));
    }
    if width == 1 && cfg.kda.ssm_state_dtype != DType::Fp32 {
        return Err(fit_failed(format!(
            "a {:?} KDA state pool is modeled only for a speculative verify; plain decode's \
             recurrent rows are fp32-pool",
            cfg.kda.ssm_state_dtype
        )));
    }
    Ok(width)
}

/// The KDA and DSA sublayer inputs for one attention group, with each request
/// classified the way vLLM's attention metadata does
/// ([`crate::arch::contract::runs_as_decode`]).
///
/// A one-token append after a cached prefix runs the decode kernels: KDA's
/// recurrent step instead of `chunk_kda` (the GDN builder splits at a decode
/// threshold of 1, `v1/attention/backends/gdn_attn.py`), and the DSA decode
/// indexer and sparse MLA (the indexer and sparse-MLA builders keep
/// `treat_short_extends_as_decodes` on without prefill context parallelism).
///
/// Under a speculative verify (`verify_width` = `k + 1` > 1) such an append
/// joins the decodes too (the GLM-5.3 NVFP4 DFlash2 fork splits by query
/// length: every request with at most `1 + k` query rows is a decode). The
/// uniform decode launch bills it a whole `verify_width` row group, so its
/// context is billed at no less than `verify_width` keys, the least a verify
/// row group can attend: a prompt chunked down to `(2, 1)` by a spent token
/// budget would otherwise present 8 query rows over 3 keys.
pub(crate) fn attention_inputs(
    prefill_chunk_pairs: &[(u32, u32)],
    decode_kv_lens: &[u32],
    verify_width: u32,
) -> (Glm53KdaAttnLocalWorkletInput, Glm53DsaAttnLocalWorkletInput) {
    let (prefills, appended) = split_short_appends(prefill_chunk_pairs);
    let mut decodes = decode_kv_lens.to_vec();
    decodes.extend(appended.into_iter().map(|context| context.max(verify_width)));
    (
        Glm53KdaAttnLocalWorkletInput {
            prefill_sequence_lengths: prefills.iter().map(|&(_, append)| append).collect(),
            decode_batch_size: decodes.len() as u32,
        },
        Glm53DsaAttnLocalWorkletInput {
            prefill_chunk_pairs: prefills,
            decode_kv_lens: decodes,
            decode_graph_replay: false,
        },
    )
}

/// Whether vLLM replays a batch of `rows` as one full CUDA graph: a uniform
/// decode batch (no prefill once short appends join the decodes, see
/// [`attention_inputs`]) within the largest captured size. vLLM's default
/// `FULL_AND_PIECEWISE` mode runs any other batch on the piecewise graphs,
/// attention eager. The DSA indexer's short-context skip is host-side, so it
/// happens only outside a full replay ([`Glm53DsaAttnLocalWorkletInput`]).
pub(crate) fn replays_full_graph(
    sorted_capture_sizes: &[u32],
    rows: u32,
    dsa: &Glm53DsaAttnLocalWorkletInput,
) -> bool {
    dsa.prefill_chunk_pairs.is_empty()
        && sorted_capture_sizes
            .last()
            .is_some_and(|&largest| rows <= largest)
}

pub(crate) fn normalize_input(
    input: &UnifiedArchInput,
    max_model_len: u32,
    sorted_capture_sizes: &[u32],
) -> std::result::Result<NormalizedBatch, String> {
    let [group] = input.groups.as_slice() else {
        return Err(format!(
            "expected exactly one tensor-parallel attention group, got {}",
            input.groups.len()
        ));
    };
    let mut prefill_tokens = 0_u32;
    for (request, &(prefix, append)) in group.prefill_chunk_pairs.iter().enumerate() {
        if append == 0 {
            return Err(format!("prefill request {request} append must be nonzero"));
        }
        let context = prefix
            .checked_add(append)
            .ok_or_else(|| format!("prefill request {request} context overflows u32"))?;
        if context > max_model_len {
            return Err(format!(
                "prefill request {request} context {context} exceeds max_model_len {max_model_len}"
            ));
        }
        prefill_tokens = prefill_tokens
            .checked_add(append)
            .ok_or("prefill token sum overflows u32")?;
    }
    if group.prefill_tokens != prefill_tokens {
        return Err(format!(
            "prefill_tokens {} must equal append sum {prefill_tokens}",
            group.prefill_tokens
        ));
    }
    for (request, &context) in group.decode_kv_lens.iter().enumerate() {
        if !(1..=max_model_len).contains(&context) {
            return Err(format!(
                "decode request {request} context {context} must be in 1..={max_model_len}"
            ));
        }
    }
    let decode_tokens = group.decode_kv_lens.len() as u32;
    if group.decode_tokens != decode_tokens {
        return Err(format!(
            "decode_tokens {} must equal decode_kv_lens length {decode_tokens}",
            group.decode_tokens
        ));
    }
    let total_tokens = prefill_tokens + decode_tokens;
    if group.batch_tokens != total_tokens {
        return Err(format!(
            "batch_tokens {} must equal prefill+decode {total_tokens}",
            group.batch_tokens
        ));
    }
    if total_tokens == 0 {
        return Err("an iteration must carry at least one token".into());
    }
    let (kda, mut dsa) = attention_inputs(&group.prefill_chunk_pairs, &group.decode_kv_lens, 1);
    dsa.decode_graph_replay = replays_full_graph(sorted_capture_sizes, total_tokens, &dsa);
    Ok(NormalizedBatch {
        total_tokens,
        request_count: group.request_count(),
        kda,
        dsa,
    })
}

pub(crate) fn atomic<K, C, F>(
    prefix: &str,
    suffix: &str,
    config: C,
    build_kernel: F,
    bridge: &PerfApiBridge,
) -> std::result::Result<Op<K>, BuildError>
where
    K: Probe,
    F: FnOnce(String, C, &PerfApiBridge) -> std::result::Result<K, BuildError>,
{
    let name = format!("{prefix}.{suffix}");
    Ok(Op::new(
        name.clone(),
        std::sync::Arc::new(build_kernel(name, config, bridge)?),
    ))
}

pub(crate) fn push<K>(op: &Op<K>, input: K::Input, ev: &mut Evaluator)
where
    K: Probe,
    K::Input: Clone + Into<SlotInput>,
{
    let metrics = op.kernel.eval(&input);
    ev.push(metrics, || input.clone().into());
}

/// A graph with TP boundaries needs vLLM's fused all-reduce workspace at
/// `tp_size`; TP1 has none.
fn refuse_unfused_all_reduce(
    parallel: &Glm53FlashVllmParallel,
) -> std::result::Result<(), BuildError> {
    let tp = u32::from(parallel.tp_size);
    match fused_all_reduce_refusal(ALL_REDUCE_BACKENDS, &parallel.gpu_name, tp) {
        Some(reason) => Err(fit_failed(format!("tp_size {tp}: {reason}"))),
        None => Ok(()),
    }
}

fn fit_failed(reason: impl Into<String>) -> BuildError {
    BuildError::FitFailed {
        kind: ARCH_KIND,
        reason: reason.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `SSENGINE_PREFILL_KERNELS` is the tuned SSEngine preset's backends file
    /// on the roles it names, on every layer kind that has the role.
    #[test]
    fn ssengine_prefill_kernels_match_the_tuned_engine_file() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("presets/tuned_engine/GLM-5.3-Flash-NVFP4/b200_pp4_prefill.backends.yaml");
        let doc: serde_yaml::Value =
            serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let backends = doc["backends"].as_mapping().unwrap();
        let kernels = SSENGINE_PREFILL_KERNELS;
        let expected: [(&str, &[&str]); 5] = [
            (".kda.chunk_prefill", kernels.kda_chunk_prefill),
            (".kda.short_conv_prefill", kernels.kda_conv_prefill),
            (".attn_mhc_post_pre", kernels.mhc_post_pre),
            (".ffn_mhc_post_pre", kernels.mhc_post_pre),
            (".dsa.indexer.topk_prefill", kernels.dsa_topk_prefill),
        ];
        for (suffix, want) in expected {
            let rows: Vec<Vec<String>> = backends
                .iter()
                .filter(|(key, _)| key.as_str().unwrap().ends_with(suffix))
                .map(|(_, value)| serde_yaml::from_value(value.clone()).unwrap())
                .collect();
            assert!(!rows.is_empty(), "no {suffix} role in {}", path.display());
            for row in rows {
                assert_eq!(row, want, "{suffix}");
            }
        }
    }

    fn state_part(layout: &KvCacheLayout, name: &str) -> KvCachePart {
        layout
            .parts
            .iter()
            .find(|part| part.name == name)
            .unwrap_or_else(|| panic!("no {name} part"))
            .clone()
    }
    use crate::arch::contract::ArchGroupInput;
    use crate::timing::routing::RoutingDistribution;

    fn model_cfg() -> Glm53FlashModelCfg {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config/glm53_flash.json");
        Glm53FlashModelCfg::from_json(&path).unwrap()
    }

    fn parallel() -> Glm53FlashVllmParallel {
        Glm53FlashVllmParallel {
            tp_size: 4,
            enable_expert_parallel: true,
            max_model_len: 8192,
            gpu_name: "NVIDIA B200".into(),
            cudagraph_capture_sizes: Vec::new(),
            kernel_path: Default::default(),
        }
    }

    #[test]
    fn graph_padding_rounds_up_to_the_next_captured_size() {
        let sizes = [1, 2, 4, 8, 16, 24];
        let padded: Vec<u32> = [1, 3, 5, 16, 17, 24, 25]
            .iter()
            .map(|&t| graph_padded_tokens(&sizes, t))
            .collect();
        assert_eq!(padded, [1, 4, 8, 16, 24, 24, 25]);
        assert_eq!(graph_padded_tokens(&[], 7), 7);
    }

    fn built() -> Glm53FlashVllmModel {
        built_with(parallel())
    }

    fn demand() -> ExpertDemand {
        ExpertDemand::popularity(&RoutingDistribution::uniform(288), 42)
    }

    fn built_with(parallel: Glm53FlashVllmParallel) -> Glm53FlashVllmModel {
        built_for(&model_cfg(), parallel)
    }

    fn nvfp4_model_cfg() -> Glm53FlashModelCfg {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config/glm53_flash_nvfp4.json");
        Glm53FlashModelCfg::from_json(&path).unwrap()
    }

    fn built_for(
        model: &Glm53FlashModelCfg,
        parallel: Glm53FlashVllmParallel,
    ) -> Glm53FlashVllmModel {
        let bridge = PerfApiBridge::new_uninit_for_test();
        bridge.enable_enumerate();
        let configs = build_configs(model, &parallel, &demand()).unwrap();
        build("unified".into(), resolve_configs(&configs), &bridge).unwrap()
    }

    /// The fused boundaries' role names are what a `backends` override moving
    /// them to DeepGEMM lists; the first pre and the terminal post, whose
    /// TileLang decomposition has no other backend's rows, are not among them.
    #[test]
    fn a_backends_override_moves_only_the_fused_mhc_boundaries() {
        let bridge = PerfApiBridge::new_uninit_for_test();
        bridge.enable_enumerate();
        let configs = build_configs(&model_cfg(), &parallel(), &demand()).unwrap();
        let roles = |bridge: &PerfApiBridge| -> Vec<String> {
            build("unified".into(), resolve_configs(&configs), bridge).unwrap();
            bridge
                .take_enum_report()
                .into_iter()
                .filter(|leaf| leaf.name.ends_with("_mhc_post_pre"))
                .map(|leaf| leaf.name)
                .collect()
        };
        let overrides: std::collections::HashMap<String, Vec<String>> = roles(&bridge)
            .into_iter()
            .map(|role| (role, vec!["deepgemm_mega_nonshifted".to_string()]))
            .collect();
        let _scope = bridge.with_backend_overrides("main", Some(&overrides));
        build("unified".into(), resolve_configs(&configs), &bridge).unwrap();
        let mhc: Vec<_> = bridge
            .take_enum_report()
            .into_iter()
            .filter(|leaf| leaf.kind.starts_with("mhc_"))
            .collect();
        let fused_boundaries = mhc
            .iter()
            .filter(|leaf| leaf.name.ends_with("_mhc_post_pre"))
            .inspect(|leaf| {
                assert_eq!(leaf.kind, "mhc_fused_post_pre_rms_norm");
                assert_eq!(leaf.backends, ["deepgemm_mega_nonshifted"], "{}", leaf.name);
            })
            .count();
        assert!(fused_boundaries > 0);
        for leaf in mhc
            .iter()
            .filter(|leaf| !leaf.name.ends_with("_mhc_post_pre"))
        {
            assert_eq!(leaf.backends, ["vllm_tilelang"], "{}", leaf.name);
        }
    }

    #[test]
    fn tp1_configs_build_but_the_all_reduce_graph_refuses_them() {
        // TP1 is the pipeline stage's and DP rank's recipe; the graph with TP
        // boundaries must refuse it cleanly instead of panicking on the
        // missing fusion workspace.
        let configs = build_configs(&model_cfg(), &layout(1, true), &demand()).unwrap();
        let bridge = PerfApiBridge::new_uninit_for_test();
        bridge.enable_enumerate();
        let error = build("unified".into(), resolve_configs(&configs), &bridge)
            .err()
            .expect("TP1 has no fused all-reduce");
        assert!(error.to_string().contains("tp_size 1"), "{error}");
    }

    /// The manifest's non-collective locations equal the map's, and the map
    /// is the given arch's.
    fn assert_map_covers(
        model: &Glm53FlashModelCfg,
        arch: &str,
        cases: &[(Glm53FlashVllmParallel, &str, usize)],
    ) {
        use std::collections::BTreeSet;
        for (parallel, map, locations) in cases {
            let manifest = built_for(model, parallel.clone()).cost_log_manifest();
            let actual: BTreeSet<_> = manifest
                .slots
                .iter()
                .filter(|slot| !matches!(slot.kind.as_str(), "all_reduce_fusion" | "all_reduce"))
                .map(|slot| slot.name.as_str())
                .collect();
            let map: serde_json::Value = serde_json::from_str(map).unwrap();
            assert_eq!(map["arch_types"], serde_json::json!([arch]));
            let mapped: BTreeSet<_> = map["locations"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| row["location"].as_str().unwrap())
                .collect();
            assert_eq!(actual, mapped);
            assert_eq!(mapped.len(), *locations);
        }
    }

    fn layout(tp_size: u16, enable_expert_parallel: bool) -> Glm53FlashVllmParallel {
        Glm53FlashVllmParallel {
            tp_size,
            enable_expert_parallel,
            ..parallel()
        }
    }

    #[test]
    fn expert_parallel_splits_whole_experts_and_moe_tp_slices_every_expert() {
        let demand = ExpertDemand::popularity(&RoutingDistribution::uniform(288), 42);
        // (tp, EP?) -> (routed configs, local experts, intermediate, heads).
        for (tp, ep, ranks, local, intermediate, heads) in [
            (4, true, 4, 72, 2048, 16),
            (8, true, 8, 36, 2048, 8),
            (4, false, 1, 288, 512, 16),
            (8, false, 1, 288, 256, 8),
        ] {
            let configs = build_configs(&model_cfg(), &layout(tp, ep), &demand).unwrap();
            let resolved = resolve_configs(&configs);
            assert_eq!(resolved.routed.len(), ranks, "tp {tp} ep {ep}");
            for routed in &resolved.routed {
                assert_eq!(routed.fused_moe.num_local_experts.get(), local);
                assert_eq!(routed.fused_moe.intermediate_size.get(), intermediate);
                assert_eq!(routed.fused_moe.num_experts.get(), 288);
            }
            assert_eq!(configs.kda.num_heads.get(), heads);
            assert_eq!(configs.dsa.num_heads.get(), heads);
            // The indexer's heads are replicated on every rank.
            assert_eq!(configs.dsa.index_num_heads.get(), 32);
            // Dense FFN and shared expert are TP-sliced in both MoE modes.
            assert_eq!(configs.dense_ffn.intermediate.get(), 12288 / u32::from(tp));
            assert_eq!(
                configs.shared_expert.intermediate.get(),
                2048 / u32::from(tp)
            );
            assert_eq!(configs.all_reduce.num_gpus, u32::from(tp));
        }
    }

    #[test]
    fn all_reduce_leaves_flashinfer_at_its_workspace_cap() {
        // vLLM's `auto` backend is MNNVL at every single-node TP. SM100 has no
        // tuned MNNVL standalone cap (`FI_MNNVL_ALLREDUCE_MAX_SIZE_MB`), so
        // MNNVL keeps the fusion budget: 32 MiB at TP4 and 1 MiB at TP8 over
        // 4096 bf16 hidden values per token.
        for (tp, cap) in [(4, 4096), (8, 128)] {
            let model = built_with(layout(tp, true));
            let configs = build_configs(&model_cfg(), &layout(tp, true), &demand()).unwrap();
            assert_eq!(configs.all_reduce.backends, ["flashinfer_mnnvl"]);
            assert_eq!(
                AllReduceFusionSpec::max_fused_tokens(&configs.all_reduce),
                cap
            );
            assert_eq!(configs.large_all_reduce.backends, ["nccl"]);
            assert_eq!(model.embedding_all_reduce.max_fused_tokens, cap);
            assert_eq!(model.embedding_all_reduce.bytes_per_token, 8192);
            for group in &model.groups {
                assert_eq!(
                    group.attn_all_reduce.as_ref().unwrap().max_fused_tokens,
                    cap
                );
                assert_eq!(group.ffn_all_reduce.as_ref().unwrap().max_fused_tokens, cap);
            }
        }
    }

    #[test]
    fn tp8_measures_mnnvl_on_its_one_shot_switch_and_cap() {
        use crate::timing::kernels::engine::KernelSpec;
        // The runner measures MNNVL at TP 2/4/8 and vLLM budgets SM100 TP8.
        for tp in [4, 8] {
            assert!(
                refuse_unfused_all_reduce(&layout(tp, true)).is_ok(),
                "TP{tp}"
            );
        }
        let configs = build_configs(&model_cfg(), &layout(8, true), &demand()).unwrap();
        // One-shot while 4096 * 8 ranks * 2 B * T <= 1 MiB: T <= 16.
        assert_eq!(
            AllReduceFusionSpec::mnnvl_max_oneshot_tokens(&configs.all_reduce),
            16
        );
        let grid = AllReduceFusionSpec::sweep_grid(&configs.all_reduce);
        let tokens = &grid.axes()[0];
        assert!(tokens.contains(&16.0) && tokens.contains(&17.0));
        assert_eq!(tokens.last(), Some(&128.0));
        // vLLM's TP16 MNNVL is multi-node; no runner measures it.
        let tp16 = refuse_unfused_all_reduce(&layout(16, true)).unwrap_err();
        assert!(
            tp16.to_string()
                .contains("flashinfer_mnnvl fused all-reduce is measured at TP [2, 4, 8]"),
            "{tp16}"
        );
    }

    #[test]
    fn eight_ranks_keep_whole_model_state_and_grow_the_routed_rank_fan_out() {
        let ep8 = built_with(layout(8, true));
        // Every rank keeps the whole MLA latent, so per-token bytes scale with
        // TP; the KDA heads split, so the per-request state only changes by
        // its padding to the hybrid block.
        let kv_layout = ep8.kv_cache_layout();
        assert_eq!(kv_layout.per_token_bytes(), 8 * 11 * (512 + 33));
        // Half the KDA heads per rank: a 1152-token hybrid block (9 x 128).
        assert_eq!(kv_layout.engine.block_tokens, Some(1152));
        let block_bytes = 1152 * 8 * 11 * (512 + 33);
        assert_eq!(
            state_part(&kv_layout, "kda")
                .overhead
                .padded_bytes_per_entry,
            Some(4 * block_bytes)
        );
        assert_eq!((ep8.gpus_per_replica(), ep8.num_attn_shards()), (8, 8));
        let moe = |ranks: usize| 2 + ranks * 18;
        let kda_dense = 6 + 12 + 5;
        let total = |ranks| 4 + 2 * kda_dense + (6 + 52 + moe(ranks)) + (6 + 12 + moe(ranks)) + 6;
        assert_eq!(ep8.n_slots, total(8));
        assert_eq!(built_with(layout(4, false)).n_slots, total(1));
        assert_eq!(built_with(layout(8, false)).n_slots, total(1));
    }

    #[test]
    fn checkpoint_config_parses_to_the_hybrid_schedule() {
        let cfg = model_cfg();
        assert_eq!((cfg.hidden, cfg.num_layers), (4096, 45));
        assert_eq!(cfg.kda_layers.len(), 34);
        assert_eq!(cfg.num_dsa_layers(), 11);
        assert_eq!(cfg.num_moe_layers(), 42);
        assert_eq!(cfg.routed_scaling, (5, 2));
        assert_eq!((cfg.index_topk, cfg.index_kpool), (2048, 4));
    }

    #[test]
    fn layer_groups_fold_to_four_scaled_runs() {
        let groups = layer_groups(&model_cfg());
        let summary: Vec<_> = groups
            .iter()
            .map(|g| (g.label.as_str(), g.layers.len()))
            .collect();
        assert_eq!(
            summary,
            [
                ("first_kda_dense", 1),
                ("kda_dense", 2),
                ("dsa_moe", 11),
                ("kda_moe", 31),
            ]
        );
        assert_eq!(groups[2].layers[..3], [3, 7, 11]);
        // 1 + 2 + 11 + 31 layers, two all-reduces each, plus the embedding.
        let all_reduces: usize = groups.iter().map(|g| 2 * g.layers.len()).sum::<usize>() + 1;
        assert_eq!(all_reduces, 91);
    }

    #[test]
    fn kv_cache_layout_follows_vllms_hybrid_groups() {
        let model = built();
        let layout = model.kv_cache_layout();
        assert_eq!(layout.per_token_bytes(), 4 * 11 * (512 + 33));
        assert_eq!(layout.engine.block_tokens, Some(2176));
        // The true state is (1 << 20) + 6144 * 3 * 2 bytes per rank and layer;
        // vLLM pads it to one 2176-token MLA page, 2.64% more.
        let true_state = (1u64 << 20) + 6144 * 3 * 2;
        let padding = (2176 * 512) as f64 / true_state as f64 - 1.0;
        assert!((padding - 0.0264).abs() < 5e-5, "{padding}");
        // The 34 KDA layers deal over ceil(34 / 11) = 4 groups, one block each,
        // and a block spans the 11 DSA layers' latent and index pages.
        let block_bytes = 2176 * 4 * 11 * (512 + 33);
        let kda = state_part(&layout, "kda");
        assert_eq!(kda.bytes_per_entry, 4 * 34 * true_state);
        assert_eq!(kda.overhead.padded_bytes_per_entry, Some(4 * block_bytes));
        let tail = state_part(&layout, "kpool_tail");
        assert_eq!(tail.overhead.padded_bytes_per_entry, Some(block_bytes));
        assert!(!tail.prefix_reusable);
        assert_eq!(layout.engine.fixed_device_bytes, block_bytes);
        assert_eq!((model.gpus_per_replica(), model.num_attn_shards()), (4, 4));
    }

    /// The fork's "Maximum concurrency for N tokens per request" at TP4 with
    /// prefix caching on, so the KDA state runs in align mode (the estimate
    /// counts one more state block per request).
    #[test]
    fn kv_cache_layout_reproduces_vllms_logged_concurrency() {
        use crate::worker::kv::{KvAccounting, KvAccountingOptions};
        let layout = built().kv_cache_layout();
        for (gib_per_rank, max_model_len, max_batch_tokens, logged) in [
            (64.11, 8192, 2048, 405.85),
            (58.42, 524_288, 2048, 19.23),
            (63.9, 131_072, 8192, 75.13),
            (6_871_947_673.0 / f64::from(1u32 << 30), 65_536, 2048, 13.15),
            (5_315_022_028.0 / f64::from(1u32 << 30), 262_144, 2048, 3.13),
        ] {
            let options = KvAccountingOptions {
                max_in_flight_tokens: Some(2 * max_batch_tokens),
                prefix_caching: true,
                ..Default::default()
            };
            let budget = (gib_per_rank * f64::from(1u32 << 30)) as u64 * 4;
            let accounting = KvAccounting::resolve(&layout, options, budget).unwrap();
            let concurrency = accounting.concurrency_at(max_model_len);
            assert!(
                (concurrency / logged - 1.0).abs() < 0.005,
                "{gib_per_rank} GiB at {max_model_len}: {concurrency} vs {logged}"
            );
        }
    }

    #[test]
    fn hybrid_block_size_follows_vllms_alignment_at_each_tp() {
        let cfgs = build_configs(
            &model_cfg(),
            &parallel(),
            &ExpertDemand::popularity(&RoutingDistribution::uniform(288), 42),
        )
        .unwrap();
        let resolved = resolve_configs(&cfgs);
        assert_eq!(
            hybrid_block_tokens(kda_layer_state_bytes_per_request(&resolved), 512),
            2_176
        );
        // TP1 / TP2 / TP8 KDA pages, as the fork's server log derives them.
        assert_eq!(hybrid_block_tokens(4_341_760, 512), 8_576);
        assert_eq!(hybrid_block_tokens(4_341_760 / 2, 512), 4_352);
        assert_eq!(hybrid_block_tokens(4_341_760 / 8, 512), 1_152);
    }

    #[test]
    fn compiled_tree_has_a_fixed_slot_count() {
        let model = built();
        // Prologue 4 (the all-reduce is a fused + large pair); per group:
        // 2 boundaries + 2 all-reduce pairs + attention (KDA 12, DSA 52) +
        // FFN (dense 5; MoE router + add + 4 ranks x 2 x (shared 5 + routed
        // branch 4: gate recompute, quant, scale transpose, fused MoE)); epilogue 4.
        let kda_dense = 6 + 12 + 5;
        let dsa_moe = 6 + 52 + 74;
        let kda_moe = 6 + 12 + 74;
        assert_eq!(model.n_slots, 4 + 2 * kda_dense + dsa_moe + kda_moe + 6);
        assert_eq!(model.cost_log_manifest().slots.len(), model.n_slots);
    }

    #[test]
    fn necessary_work_map_covers_the_compiled_locations() {
        // Kpool DSA work is per-request in context, so the labeler needs each KV length.
        assert!(built().logs_decode_kv_lens());
        // The analyzer picks the map whose locations equal the manifest's, so
        // each routed-rank fan-out has its own. MoE TP4 and TP8 share one.
        let moe_tp = include_str!(
            "../../../model/work/location_maps/glm53_flash_vllm_fp8_kda_dsa_moe_unified_moe_tp.json"
        );
        assert_map_covers(
            &model_cfg(),
            ARCH_KIND,
            &[
                (
                    layout(4, true),
                    include_str!(
                        "../../../model/work/location_maps/glm53_flash_vllm_fp8_kda_dsa_moe_unified.json"
                    ),
                    147,
                ),
                (
                    layout(8, true),
                    include_str!(
                        "../../../model/work/location_maps/glm53_flash_vllm_fp8_kda_dsa_moe_unified_ep8.json"
                    ),
                    163,
                ),
                (layout(4, false), moe_tp, 135),
                (layout(8, false), moe_tp, 135),
            ],
        );
    }

    #[test]
    fn nvfp4_map_drops_the_bf16_shared_experts_quant() {
        let moe_tp = include_str!(
            "../../../model/work/location_maps/glm53_flash_vllm_nvfp4_kda_dsa_moe_unified_moe_tp.json"
        );
        // Each MoE layer group loses its shared expert's two quant leaves and
        // the scale transpose: 2 groups x 3 leaves fewer than FP8.
        assert_map_covers(
            &nvfp4_model_cfg(),
            "glm53_flash_vllm_nvfp4_kda_dsa_moe",
            &[
                (
                    layout(4, true),
                    include_str!(
                        "../../../model/work/location_maps/glm53_flash_vllm_nvfp4_kda_dsa_moe_unified.json"
                    ),
                    141,
                ),
                (
                    layout(8, true),
                    include_str!(
                        "../../../model/work/location_maps/glm53_flash_vllm_nvfp4_kda_dsa_moe_unified_ep8.json"
                    ),
                    157,
                ),
                (layout(4, false), moe_tp, 129),
                (layout(8, false), moe_tp, 129),
            ],
        );
    }

    /// The shipped NVFP4 config with its `quantization_config` edited.
    fn nvfp4_config_with(edit: impl FnOnce(&mut Value)) -> Result<Glm53FlashModelCfg> {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config/glm53_flash_nvfp4.json");
        let mut root: Value =
            serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        edit(root.get_mut("quantization_config").unwrap());
        Glm53FlashModelCfg::from_value(&root)
    }

    fn ignore_list(quant: &mut Value) -> &mut Vec<Value> {
        quant["ignore"].as_array_mut().unwrap()
    }

    #[test]
    fn nvfp4_ignore_list_must_match_the_modeled_bf16_set() {
        let error = |edit: fn(&mut Value)| nvfp4_config_with(edit).unwrap_err().to_string();
        assert!(nvfp4_config_with(|_| {}).is_ok());
        // One layer's attention converted to FP4 is not modeled.
        let msg = error(|q| {
            ignore_list(q).retain(|e| e != "model.language_model.layers.7.self_attn*");
        });
        assert!(msg.contains("layer 7 self_attn*"), "{msg}");
        // Nor one MoE layer's shared expert.
        let msg = error(|q| {
            ignore_list(q).retain(|e| e != "model.language_model.layers.30.mlp.shared_experts*");
        });
        assert!(msg.contains("layer 30 mlp.gate"), "{msg}");
        // A whole body layer left BF16, or a dense layer's FFN, is refused.
        for entry in [
            "model.language_model.layers.0*",
            "model.language_model.layers.1.mlp*",
            "model.language_model.layers.12.mlp.experts*",
            "model.language_model.layers.1.mlp.gate",
        ] {
            let msg = nvfp4_config_with(|q| ignore_list(q).push(entry.into()))
                .unwrap_err()
                .to_string();
            assert!(msg.contains(entry), "{entry}: {msg}");
        }
        // MTP layers past num_hidden_layers may be ignored whole.
        assert!(nvfp4_config_with(|q| ignore_list(q).push("model.layers.46*".into())).is_ok());
        let msg = error(|q| q["config_groups"]["group_0"]["weights"]["group_size"] = 32.into());
        assert!(msg.contains("16-element groups"), "{msg}");
        let msg = error(|q| q["kv_cache_scheme"]["num_bits"] = 16.into());
        assert!(msg.contains("8-bit KV cache"), "{msg}");
    }

    #[test]
    fn nvfp4_checkpoint_runs_fp4_dense_and_routed_and_a_bf16_shared_expert() {
        let model = nvfp4_model_cfg();
        assert_eq!(model.quant, Glm53FlashQuant::Nvfp4);
        assert_eq!(model_cfg().quant, Glm53FlashQuant::Fp8Block);
        // Same graph dimensions: only quantization_config differs.
        assert_eq!(
            Glm53FlashModelCfg {
                quant: Glm53FlashQuant::Fp8Block,
                ..model.clone()
            },
            model_cfg()
        );
        let resolved = resolve_configs(&build_configs(&model, &parallel(), &demand()).unwrap());
        assert_eq!(resolved.dense_ffn.gate_up.dtype, DType::Nvfp4E2m1);
        assert_eq!(resolved.dense_ffn.gate_up.backends, ["flashinfer_cutedsl"]);
        assert!(matches!(
            resolved.dense_ffn.down_quant,
            Some(crate::worklet::Glm53ActivationQuantConfig::Nvfp4(_))
        ));
        assert_eq!(resolved.shared_expert.gate_up.dtype, DType::Bf16);
        assert!(resolved.shared_expert.gate_up_quant.is_none());
        for routed in &resolved.routed {
            assert_eq!(routed.fused_moe.weight_format, DType::Nvfp4E2m1);
            assert_eq!(routed.fused_moe.backends, ["flashinfer_trtllm_sm100"]);
            assert_eq!(routed.fused_moe.routing_method, "deepseek_v3");
        }
    }

    fn leaf_order(node: &CostNode, out: &mut Vec<usize>) {
        match node {
            CostNode::Leaf(slot) => out.push(*slot),
            CostNode::Sum(children)
            | CostNode::Max { children, .. }
            | CostNode::Parallel { children, .. } => {
                children.iter().for_each(|child| leaf_order(child, out))
            }
            CostNode::Scale { child, .. } | CostNode::Labeled { child, .. } => {
                leaf_order(child, out)
            }
        }
    }

    #[test]
    fn leaves_appear_in_slot_order_so_labels_match_eval_pushes() {
        for model in [built(), built_for(&nvfp4_model_cfg(), parallel())] {
            let mut order = Vec::new();
            leaf_order(&model.cost_tree().root, &mut order);
            assert_eq!(order, (0..order.len()).collect::<Vec<_>>());
            assert_eq!(model.cost_log_manifest().slots.len(), model.n_slots);
        }
    }

    #[test]
    fn normalize_splits_the_mixed_capture_shape() {
        let input = UnifiedArchInput {
            redistributed_prefix_tokens: Vec::new(),
            groups: vec![ArchGroupInput {
                batch_tokens: 2048,
                prefill_tokens: 2019,
                decode_tokens: 29,
                prefill_chunk_pairs: vec![(0, 2019)],
                decode_kv_lens: vec![3000; 29],
                total_kv_len: 0,
            }],
            tokens_per_source_rank: Vec::new(),
            back_pass: None,
        };
        let batch = normalize_input(&input, 8192, &[]).unwrap();
        assert_eq!((batch.total_tokens, batch.request_count), (2048, 30));
        assert_eq!(batch.kda.prefill_sequence_lengths, [2019]);
        assert_eq!(batch.kda.decode_batch_size, 29);
        assert_eq!(batch.dsa.decode_kv_lens.len(), 29);
        let mut bad = input.clone();
        bad.groups[0].decode_kv_lens = vec![9000; 29];
        assert!(normalize_input(&bad, 8192, &[]).is_err());
    }
}
