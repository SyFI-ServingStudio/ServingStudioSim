//! Amazon Ergo MXFP4 (`ErgoForCausalLM`, 64 layers: 1 dense + 63 MoE) under
//! vLLM (`amazon-fmr-ergo`, `deep_gemm_mega_moe`, sequence-parallel residual,
//! FlashInfer + TRT-LLM attention) verifying the DSpark block proposer
//! (`Amazon-FMR/Ergo-dspark`, 5 BF16 SWA-32768 layers, `block_size = 8`,
//! `markov_rank = 256`).
//!
//! ```text
//! prologue           embed_lookup, embed_rs, l0_in_norm
//! layer_0            attn (SWA-512 BF16 KV), dense_mlp (ReLU², SP AG/RS)   (x1)
//! swa_moe_layers     attn (SWA-512 BF16 KV), mega_moe (EP8, no outer SP)   (x47)
//! global_moe_layers  attn (Global FP8 KV + balanced decode), mega_moe      (x16)
//! aux_gather         row_all_gather for DSpark target layers [1,16,31,46,61] (x5)
//! epilogue           final_ag, lm_head, batch_sharded_{all_to_all,sample,gather}
//! draft              fc, hidden_norm, mask_embed + AR, 5 SWA-32768 BF16
//!                    layers (vllm_fa4_split32 + AR fusion), final_norm,
//!                    lm_head, 8 sequential Markov steps (DsparkMarkovStepOp)
//! ```

use std::path::Path;
use std::sync::Arc;

use anyhow::{ensure, Context, Result};
use serde_json::Value;

use crate::arch::contract::{
    split_short_appends, IterwiseUnifiedModel, SpeculativeArchInput, SpeculativeUnifiedModel,
    UnifiedArchInput,
};
use crate::arch::kv_layout::{
    EngineOverhead, KvCacheLayout, KvCachePart, KvPrecision, ModelRole, PartStorage,
};
use crate::common::Fabric;
use crate::op::spec::{DsparkMarkovStepConfig, DsparkMarkovStepInput, DsparkMarkovStepOp};
use crate::op::Op;
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::expert_placement::SlotPlacement;
use crate::timing::kernels::moe_ep_all_gather::MoeEpCollectiveKernelInput;
use crate::timing::kernels::{
    AllReduceFusionKernel, AllReduceFusionKernelConfig, AllReduceFusionKernelInput,
    AllReduceFusionSpec, AllReduceKernel, AllReduceKernelConfig, AllReduceKernelInput,
    ElementwiseKernel, ElementwiseKernelConfig, ElementwiseKernelInput, FlashinferAttnRectKernel,
    FlashinferAttnRectKernelConfig, FlashinferAttnRectKernelInput, MoeEpReduceScatterKernel,
    MoeEpReduceScatterKernelConfig, RmsNormKernel, RmsNormKernelConfig, RmsNormKernelInput,
    RowAllGatherKernel, RowAllGatherKernelConfig, SiluAndMulKernel, SiluAndMulKernelConfig,
    SiluAndMulKernelInput, SingleGemmKernel, SingleGemmKernelConfig, SingleGemmKernelInput,
};
use crate::timing::result::Probe;
use crate::timing::{
    BuildError, CostManifest, CostNode, CostTree, CostTreeBuilder, Evaluator, FlatCostNode,
    LeafMetrics, PerfApiBridge, SlotInput,
};
use crate::worklet::{
    ErgoAttnTpWorklet, ErgoAttnTpWorkletConfig, ErgoAttnTpWorkletInput, ErgoDenseMlpTpWorklet,
    ErgoDenseMlpTpWorkletConfig, ErgoDenseMlpTpWorkletInput, ErgoMegaMoeEpWorklet,
    ErgoMegaMoeEpWorkletConfig, ErgoMegaMoeEpWorkletInput,
};

const ARCH_KIND: &str = "ergo_vllm_mxfp4_tp_attn_ep_moe_dspark";
pub const DEFAULT_FUSED_AG_MIN_ROWS: u32 = 2048;
pub const DEFAULT_FUSED_RS_MIN_ROWS: u32 = 1024;
/// SGLang `CustomAllreduce._MAX_CAR_SIZE` (CUDA): 8 MiB.
pub const SGLANG_CUSTOM_AR_MAX_BYTES: u64 = 8192 * 1024;
/// Pool 0 KV block size in tokens (matches live vLLM Pool 0 `256 KiB/block/GPU`
/// page geometry; yields `56.39x` vs live vLLM `56.34x` at 131K context).
pub(crate) const KV_BLOCK_TOKENS: u32 = 32;

/// Pool 0 null-block overhead per GPU (`256 KiB/GPU`, 1 Pool 0 page).
pub(crate) const POOL0_NULL_BLOCK_BYTES_PER_GPU: u64 = 262_144;

fn fit_failed(reason: impl Into<String>) -> BuildError {
    BuildError::FitFailed {
        kind: ARCH_KIND,
        reason: reason.into(),
    }
}

fn u_field(obj: &Value, key: &str) -> Result<u32> {
    let v = obj
        .get(key)
        .and_then(Value::as_u64)
        .with_context(|| format!("missing integer field `{key}`"))?;
    u32::try_from(v).with_context(|| format!("field `{key}` = {v} overflows u32"))
}

// ---------------------------------------------------------------------------
// Checkpoint configs

#[derive(Clone, Debug)]
pub struct ErgoModelCfg {
    pub hidden_size: u32,
    pub num_hidden_layers: u32,
    pub num_dense_blocks: u32,
    pub first_dense_intermediate_size: u32,
    pub num_attention_heads: u32,
    pub num_key_value_heads: u32,
    pub head_dim: u32,
    pub global_attention_every_n_layers: u32,
    pub local_attention_window: u32,
    pub num_experts: u32,
    pub num_experts_per_tok: u32,
    pub moe_intermediate_size: u32,
    pub shared_intermediate_size: u32,
    pub vocab_size: u32,
}

impl ErgoModelCfg {
    pub fn from_json(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading Ergo config {}", path.display()))?;
        let root: Value = serde_json::from_str(&text)
            .with_context(|| format!("parsing Ergo config {}", path.display()))?;
        let cfg = Self {
            hidden_size: u_field(&root, "hidden_size")?,
            num_hidden_layers: u_field(&root, "num_hidden_layers")?,
            num_dense_blocks: u_field(&root, "num_dense_blocks")?,
            first_dense_intermediate_size: u_field(&root, "first_dense_intermediate_size")?,
            num_attention_heads: u_field(&root, "num_attention_heads")?,
            num_key_value_heads: u_field(&root, "num_key_value_heads")?,
            head_dim: u_field(&root, "head_dim")?,
            global_attention_every_n_layers: u_field(&root, "global_attention_every_n_layers")?,
            local_attention_window: u_field(&root, "local_attention_window")?,
            num_experts: u_field(&root, "num_experts")?,
            num_experts_per_tok: u_field(&root, "num_experts_per_tok")?,
            moe_intermediate_size: u_field(&root, "moe_intermediate_size")?,
            shared_intermediate_size: u_field(&root, "shared_intermediate_size")?,
            vocab_size: u_field(&root, "vocab_size")?,
        };
        ensure!(
            cfg.num_dense_blocks == 1,
            "Ergo arch expects num_dense_blocks == 1, got {}",
            cfg.num_dense_blocks
        );
        ensure!(
            cfg.global_attention_every_n_layers > 0
                && cfg.num_hidden_layers % cfg.global_attention_every_n_layers == 0,
            "num_hidden_layers {} must divide by global_attention_every_n_layers {}",
            cfg.num_hidden_layers,
            cfg.global_attention_every_n_layers
        );
        Ok(cfg)
    }

    pub fn num_global_layers(&self) -> u32 {
        self.num_hidden_layers / self.global_attention_every_n_layers
    }

    pub fn num_swa_layers(&self) -> u32 {
        self.num_hidden_layers - self.num_global_layers()
    }

    pub fn num_moe_layers(&self) -> u32 {
        self.num_hidden_layers - self.num_dense_blocks
    }

    /// SWA MoE layers = total SWA layers minus layer 0 (which is SWA + dense MLP).
    pub fn num_swa_moe_layers(&self) -> u32 {
        self.num_swa_layers() - self.num_dense_blocks
    }

    /// Exact per-GPU resident target weight bytes under TP `tp` and EP `ep`.
    /// Matches live `8×B200` capture (`~86.88 GiB/GPU`).
    pub fn per_gpu_weight_bytes(&self, tp: u32, ep: u32) -> u64 {
        let h = u64::from(self.hidden_size);
        let tp64 = u64::from(tp);
        let ep64 = u64::from(ep);
        let v_shard = u64::from(self.vocab_size) / tp64;
        // FP32 VocabParallelEmbedding + BF16 ParallelLMHead
        let embed_and_head = v_shard * h * 4 + v_shard * h * 2;
        // 64 layers BF16 attention projections (wqkv + wo)
        let qkv_out = u64::from((self.num_attention_heads + 2 * self.num_key_value_heads) / tp)
            * u64::from(self.head_dim);
        let o_in = u64::from(self.num_attention_heads / tp) * u64::from(self.head_dim);
        let attn = u64::from(self.num_hidden_layers) * ((qkv_out + o_in) * h * 2);
        // Layer 0 dense non-gated ReLU² MLP (2 matrices, BF16, TP-sharded)
        let dense_i = u64::from(self.first_dense_intermediate_size) / tp64;
        let dense_mlp = u64::from(self.num_dense_blocks) * (2 * dense_i * h * 2);
        // Layers 1..63 MegaMoE:
        // - Routed MXFP4 (E2M1 0.5B + 1B E8M0 scale per 32 elems = 17/32 B/elem), 2 matrices
        let moe_layers = u64::from(self.num_moe_layers());
        let local_experts = u64::from(self.num_experts) / ep64;
        let routed_elems = local_experts * 2 * u64::from(self.moe_intermediate_size) * h;
        let routed = moe_layers * (routed_elems * 17 / 32);
        // - Replicated BF16 shared expert (2 matrices)
        let shared = moe_layers * (2 * u64::from(self.shared_intermediate_size) * h * 2);
        // - Router gate (BF16) + router_bias (FP32) + per-expert & shared post-norm scales (FP32)
        let router_and_norms = moe_layers
            * (u64::from(self.num_experts) * h * 2
                + u64::from(self.num_experts) * 4
                + (local_experts + 1) * h * 4)
            // Sandwich norms + residual gate coeffs (FP32)
            + u64::from(self.num_hidden_layers) * 6 * h * 4
            + h * 4;
        embed_and_head + attn + dense_mlp + routed + shared + router_and_norms
    }
}

#[derive(Clone, Debug)]
pub struct ErgoDsparkCfg {
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub num_hidden_layers: u32,
    pub num_attention_heads: u32,
    pub num_key_value_heads: u32,
    pub head_dim: u32,
    pub sliding_window: u32,
    pub block_size: u32,
    pub num_aux_layers: u32,
    pub markov_rank: u32,
    pub vocab_size: u32,
}

impl ErgoDsparkCfg {
    pub fn from_json(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading Ergo DSpark config {}", path.display()))?;
        let root: Value = serde_json::from_str(&text)
            .with_context(|| format!("parsing Ergo DSpark config {}", path.display()))?;
        let num_aux_layers = root
            .get("dflash_config")
            .and_then(|d| d.get("target_layer_ids"))
            .and_then(Value::as_array)
            .or_else(|| {
                root.get("aux_hidden_state_layer_ids")
                    .and_then(Value::as_array)
            })
            .context("missing dflash_config.target_layer_ids")?
            .len() as u32;
        Ok(Self {
            hidden_size: u_field(&root, "hidden_size")?,
            intermediate_size: u_field(&root, "intermediate_size")?,
            num_hidden_layers: u_field(&root, "num_hidden_layers")?,
            num_attention_heads: u_field(&root, "num_attention_heads")?,
            num_key_value_heads: u_field(&root, "num_key_value_heads")?,
            head_dim: u_field(&root, "head_dim")?,
            sliding_window: u_field(&root, "sliding_window")?,
            block_size: u_field(&root, "block_size")?,
            num_aux_layers,
            markov_rank: u_field(&root, "markov_rank")?,
            vocab_size: u_field(&root, "vocab_size")?,
        })
    }

    /// Exact per-GPU resident DSpark draft weight bytes under TP `tp`.
    /// Matches live `8×B200` capture (`~1.52 GiB/GPU`; draft shares target embed/lm_head).
    pub fn per_gpu_weight_bytes(&self, tp: u32) -> u64 {
        let h = u64::from(self.hidden_size);
        let tp64 = u64::from(tp);
        let fc = u64::from(self.num_aux_layers) * h * h * 2;
        let qkv = u64::from((self.num_attention_heads + 2 * self.num_key_value_heads) / tp)
            * u64::from(self.head_dim)
            * h
            * 2;
        let ctx_kv =
            u64::from(2 * self.num_key_value_heads / tp) * u64::from(self.head_dim) * h * 2;
        let o_proj = u64::from(self.num_attention_heads / tp) * u64::from(self.head_dim) * h * 2;
        let mlp = 3 * (u64::from(self.intermediate_size) / tp64) * h * 2;
        let layers = u64::from(self.num_hidden_layers) * (qkv + ctx_kv + o_proj + mlp);
        // Markov head: markov_w1 (V x r, replicated) + markov_w2 ((V / tp) x r,
        // ParallelLMHead TP-sharded) in BF16.
        let markov_w1 = u64::from(self.vocab_size) * u64::from(self.markov_rank) * 2;
        let markov_w2 = (u64::from(self.vocab_size) / tp64) * u64::from(self.markov_rank) * 2;
        fc + layers + markov_w1 + markov_w2
    }
}

// ---------------------------------------------------------------------------
// Backends & Parallelism

#[derive(Clone, Debug)]
pub struct ErgoBackends {
    pub bf16_gemm: Vec<&'static str>,
    pub router_gemm: Vec<&'static str>,
    pub elementwise: Vec<&'static str>,
    pub rms_norm: Vec<&'static str>,
    pub act: Vec<&'static str>,
    pub sp_collective: Vec<&'static str>,
    pub fused_ag_gemm: Vec<&'static str>,
    pub cute_gemm_rs: Vec<&'static str>,
    pub trtllm_attn: Vec<&'static str>,
    pub kv_append: Vec<&'static str>,
    pub topk: Vec<&'static str>,
    pub mega_moe: Vec<&'static str>,
    pub sandwich_norm: Vec<&'static str>,
    pub draft_attn: Vec<&'static str>,
    pub draft_ar_fusion: Vec<&'static str>,
    pub draft_ar_large: Vec<&'static str>,
}

impl Default for ErgoBackends {
    fn default() -> Self {
        Self {
            bf16_gemm: vec!["torch_linear_vllm"],
            router_gemm: vec!["torch_cublas"],
            elementwise: vec!["triton_vllm"],
            rms_norm: vec!["vllm_cuda"],
            act: vec!["vllm_cuda"],
            sp_collective: vec!["mnnvl_lamport"],
            fused_ag_gemm: vec!["vllm_symm_mem"],
            cute_gemm_rs: vec!["vllm_cutedsl"],
            trtllm_attn: vec!["flashinfer_trtllm_gen"],
            kv_append: vec!["vllm_cuda"],
            topk: vec!["vllm_cuda"],
            mega_moe: vec!["deepgemm_sm100"],
            sandwich_norm: vec!["vllm_triton"],
            draft_attn: vec!["vllm_fa4_split32"],
            draft_ar_fusion: vec!["flashinfer_mnnvl"],
            draft_ar_large: vec!["nccl"],
        }
    }
}

#[derive(Clone, Debug)]
pub struct ErgoParallel {
    pub tp_size: u16,
    pub dp_size: u16,
    pub gpu_name: String,
    pub ep_fabric: Fabric,
    pub max_model_len: u32,
    pub max_batch_tokens: u32,
    pub cudagraph_capture_sizes: Vec<u32>,
    pub draft_tokens: u32,
    pub fused_ag_min_rows: u32,
    pub fused_rs_min_rows: u32,
    /// `false`: SGLang's replicated residual with TP all-reduces (see
    /// `IterArchSel::ErgoVllmMxfp4TpAttnEpMoeDspark::residual`).
    pub sequence_parallel: bool,
    /// Scale on large-message NCCL all-reduces (see the arch config field).
    pub nccl_allreduce_time_scale: f32,
    /// Scale on the prefill-attention kernel (see the arch config field).
    pub prefill_attn_time_scale: f32,
    pub backends: ErgoBackends,
}

impl ErgoParallel {
    pub fn ep_size(&self) -> u16 {
        self.tp_size * self.dp_size
    }

    pub fn max_step_rows(&self) -> u32 {
        self.cudagraph_capture_sizes
            .iter()
            .copied()
            .max()
            .unwrap_or(self.max_batch_tokens)
            .max(self.max_batch_tokens)
    }
}

// ---------------------------------------------------------------------------
// Helpers

fn atomic<K, C, F>(
    prefix: &str,
    suffix: &str,
    cfg: C,
    build: F,
    bridge: &PerfApiBridge,
) -> std::result::Result<Op<K>, BuildError>
where
    K: Probe,
    F: FnOnce(String, C, &PerfApiBridge) -> std::result::Result<K, BuildError>,
{
    let name = format!("{prefix}.{suffix}");
    Ok(Op::new(name.clone(), Arc::new(build(name, cfg, bridge)?)))
}

fn push<K>(op: &Op<K>, input: K::Input, zero: bool, ev: &mut Evaluator)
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

fn ew(b: &ErgoBackends, gpu: &str, input: u32, output: u32) -> ElementwiseKernelConfig {
    ElementwiseKernelConfig {
        backends: b.elementwise.clone(),
        gpu_name: gpu.to_string(),
        input_bytes_per_token: input.into(),
        output_bytes_per_token: output.into(),
    }
}

fn norm(b: &ErgoBackends, gpu: &str, hidden: u32) -> RmsNormKernelConfig {
    RmsNormKernelConfig {
        backends: b.rms_norm.clone(),
        gpu_name: gpu.to_string(),
        hidden: hidden.into(),
        dtype: DType::Bf16,
    }
}

fn gemm(b: &[&'static str], gpu: &str, n: u32, k: u32) -> SingleGemmKernelConfig {
    SingleGemmKernelConfig {
        backends: b.to_vec(),
        gpu_name: gpu.to_string(),
        n: n.into(),
        k: k.into(),
        dtype: DType::Bf16,
    }
}

pub(crate) fn graph_padded(sizes: &[u32], tokens: u32) -> u32 {
    if tokens == 0 || sizes.is_empty() {
        return tokens;
    }
    sizes
        .iter()
        .copied()
        .find(|&s| s >= tokens)
        .unwrap_or(tokens)
}

// ---------------------------------------------------------------------------
// Draft stage (DSpark: 5 BF16 SWA-32768 layers + 8 sequential Markov steps)

struct DraftTpAllReduce {
    fused: Op<AllReduceFusionKernel>,
    large: Option<Op<AllReduceKernel>>,
    max_fused_tokens: u32,
    bytes_per_token: u64,
    large_time_scale: f32,
}

impl DraftTpAllReduce {
    fn build(
        prefix: &str,
        suffix: &str,
        parallel: &ErgoParallel,
        hidden: u32,
        bridge: &PerfApiBridge,
    ) -> std::result::Result<Self, BuildError> {
        let fused_cfg = AllReduceFusionKernelConfig {
            backends: parallel.backends.draft_ar_fusion.clone(),
            gpu_name: parallel.gpu_name.clone(),
            num_gpus: u32::from(parallel.tp_size),
            hidden_dim: hidden,
            dtype: DType::Bf16,
            fabric: Fabric::Nvlink,
            fused_token_limit: None,
        };
        let max_fused_tokens = AllReduceFusionSpec::max_fused_tokens(&fused_cfg);
        let max_rows = parallel.max_step_rows();
        let large = if max_rows <= max_fused_tokens {
            None
        } else {
            Some(atomic(
                prefix,
                &format!("{suffix}_large"),
                AllReduceKernelConfig {
                    backends: parallel.backends.draft_ar_large.clone(),
                    gpu_name: parallel.gpu_name.clone(),
                    num_gpus: u32::from(parallel.tp_size),
                    fabric: Fabric::Nvlink,
                },
                AllReduceKernel::build,
                bridge,
            )?)
        };
        Ok(Self {
            fused: atomic(
                prefix,
                suffix,
                fused_cfg,
                AllReduceFusionKernel::build,
                bridge,
            )?,
            large,
            max_fused_tokens,
            bytes_per_token: u64::from(hidden) * 2,
            large_time_scale: parallel.nccl_allreduce_time_scale,
        })
    }

    fn compile(&self, b: &mut CostTreeBuilder) -> CostNode {
        let mut children = vec![self.fused.compile(b)];
        if let Some(large) = &self.large {
            children.push(large.compile(b));
        }
        CostNode::Sum(children)
    }

    fn eval(&self, rows: u32, ev: &mut Evaluator) {
        let zero = rows == 0;
        let use_fused = !zero && (rows <= self.max_fused_tokens || self.large.is_none());
        push(
            &self.fused,
            AllReduceFusionKernelInput { num_tokens: rows },
            !use_fused,
            ev,
        );
        if let Some(large) = &self.large {
            let input = AllReduceKernelInput {
                message_size_bytes: u64::from(rows) * self.bytes_per_token,
            };
            let mut metrics = if zero || use_fused {
                LeafMetrics::ZERO
            } else {
                large.kernel.eval(&input)
            };
            metrics.m.time_ms *= self.large_time_scale;
            metrics.m.energy_j *= self.large_time_scale;
            ev.push(metrics, || input.clone().into());
        }
    }
}

/// One SGLang TP all-reduce, priced by message size the way
/// `GroupCoordinator.all_reduce` routes it (parallel_state.py at 64f2f82a2c42):
/// the IPC `CustomAllreduce` up to `_MAX_CAR_SIZE` = 8 MiB -- one-shot while
/// small (profile DB `flashinfer_mnnvl`, measured to 64 rows at hidden 8192),
/// two-shot above (`flashinfer_mnnvl_unbudgeted_twoshot`) -- and pynccl beyond,
/// scaled by `nccl_allreduce_time_scale` (e.g. when the serving image runs NCCL's ring).
struct SglangTpAllReduce {
    oneshot: Op<AllReduceFusionKernel>,
    twoshot: Op<AllReduceFusionKernel>,
    nccl: Op<AllReduceKernel>,
    oneshot_max_rows: u32,
    custom_max_rows: u32,
    bytes_per_row: u64,
    nccl_time_scale: f32,
}

/// Rows the one-shot IPC rows of the profile DB cover at hidden 8192 on 8 GPUs.
const SGLANG_ONESHOT_MAX_ROWS: u32 = 64;

impl SglangTpAllReduce {
    fn build(
        prefix: &str,
        suffix: &str,
        parallel: &ErgoParallel,
        hidden: u32,
        bridge: &PerfApiBridge,
    ) -> std::result::Result<Self, BuildError> {
        let tp = u32::from(parallel.tp_size);
        let bytes_per_row = u64::from(hidden) * 2;
        let custom_max_rows = (SGLANG_CUSTOM_AR_MAX_BYTES / bytes_per_row) as u32;
        let cfg = |backend: &'static str, limit: u32| AllReduceFusionKernelConfig {
            backends: vec![backend],
            gpu_name: parallel.gpu_name.clone(),
            num_gpus: tp,
            hidden_dim: hidden,
            dtype: DType::Bf16,
            fabric: Fabric::Nvlink,
            fused_token_limit: Some(limit),
        };
        Ok(Self {
            oneshot: atomic(
                prefix,
                &format!("{suffix}_oneshot"),
                cfg("flashinfer_mnnvl", SGLANG_ONESHOT_MAX_ROWS),
                AllReduceFusionKernel::build,
                bridge,
            )?,
            twoshot: atomic(
                prefix,
                &format!("{suffix}_twoshot"),
                cfg("flashinfer_mnnvl_unbudgeted_twoshot", custom_max_rows),
                AllReduceFusionKernel::build,
                bridge,
            )?,
            nccl: atomic(
                prefix,
                &format!("{suffix}_nccl"),
                AllReduceKernelConfig {
                    backends: vec!["nccl"],
                    gpu_name: parallel.gpu_name.clone(),
                    num_gpus: tp,
                    fabric: Fabric::Nvlink,
                },
                AllReduceKernel::build,
                bridge,
            )?,
            oneshot_max_rows: SGLANG_ONESHOT_MAX_ROWS,
            custom_max_rows,
            bytes_per_row,
            nccl_time_scale: parallel.nccl_allreduce_time_scale,
        })
    }

    fn compile(&self, b: &mut CostTreeBuilder) -> CostNode {
        CostNode::Sum(vec![
            self.oneshot.compile(b),
            self.twoshot.compile(b),
            self.nccl.compile(b),
        ])
    }

    /// Which path SGLang takes for a `rows`-row all-reduce: 0 none, 1 one-shot
    /// IPC, 2 two-shot IPC, 3 NCCL.
    fn tier(&self, rows: u32) -> u8 {
        if rows == 0 {
            0
        } else if rows <= self.oneshot_max_rows {
            1
        } else if rows <= self.custom_max_rows {
            2
        } else {
            3
        }
    }

    fn eval(&self, rows: u32, ev: &mut Evaluator) {
        let tier = self.tier(rows);
        push(
            &self.oneshot,
            AllReduceFusionKernelInput { num_tokens: rows },
            tier != 1,
            ev,
        );
        push(
            &self.twoshot,
            AllReduceFusionKernelInput { num_tokens: rows },
            tier != 2,
            ev,
        );
        let input = AllReduceKernelInput {
            message_size_bytes: u64::from(rows) * self.bytes_per_row,
        };
        let mut metrics = if tier == 3 {
            self.nccl.kernel.eval(&input)
        } else {
            LeafMetrics::ZERO
        };
        metrics.m.time_ms *= self.nccl_time_scale;
        metrics.m.energy_j *= self.nccl_time_scale;
        ev.push(metrics, || input.clone().into());
    }
}

/// SGLang Ergo's target all-reduces under a replicated residual
/// (`python/sglang/srt/models/ergo.py`, sgl-project/sglang#54467):
/// `VocabParallelEmbedding`, attention `wo` (row-parallel), layer 0's dense MLP
/// `down`, and per MoE layer `ErgoMoEFeedForward._reduce_allreduce_ep`: on an
/// extend the TP-sharded shared expert's `down` and the routed experts reduce
/// separately (`moe_a`, `moe_b`, T rows each); on decode / target-verify they are
/// packed into one 2T-row all-reduce (`moe_a`, `moe_b` zero).
struct ReplicatedAllReduces {
    embed: SglangTpAllReduce,
    l0_attn: SglangTpAllReduce,
    l0_mlp: SglangTpAllReduce,
    swa_attn: SglangTpAllReduce,
    swa_moe_a: SglangTpAllReduce,
    swa_moe_b: SglangTpAllReduce,
    global_attn: SglangTpAllReduce,
    global_moe_a: SglangTpAllReduce,
    global_moe_b: SglangTpAllReduce,
    /// `shared_expert_output_norm` (`fused_rmsnorm`, residual = routed) on all
    /// T rows after the all-reduce, per MoE layer. MegaMoE prices it on T/ep rows.
    swa_shared_norm: Op<RmsNormKernel>,
    global_shared_norm: Op<RmsNormKernel>,
}

impl ReplicatedAllReduces {
    fn eval_moe(
        a: &SglangTpAllReduce,
        b: &SglangTpAllReduce,
        rows: u32,
        extend: bool,
        ev: &mut Evaluator,
    ) {
        if extend {
            a.eval(rows, ev);
            b.eval(rows, ev);
        } else {
            a.eval(2 * rows, ev);
            b.eval(0, ev);
        }
    }
}

struct DraftLayer {
    in_norm: Op<RmsNormKernel>,
    ctx_kv: Op<SingleGemmKernel>,
    ctx_kv_store: Op<ElementwiseKernel>,
    qkv: Op<SingleGemmKernel>,
    qk_norm_rope: Op<ElementwiseKernel>,
    attention: Op<FlashinferAttnRectKernel>,
    o_proj: Op<SingleGemmKernel>,
    attn_ar: Option<DraftTpAllReduce>,
    post_norm: Op<RmsNormKernel>,
    gate_up: Op<SingleGemmKernel>,
    act: Op<SiluAndMulKernel>,
    down: Op<SingleGemmKernel>,
    mlp_ar: Option<DraftTpAllReduce>,
}

struct DraftStage {
    num_layers: u32,
    block: u32,
    window: u32,
    draft_tokens: u32,
    fc: Op<SingleGemmKernel>,
    hidden_norm: Op<RmsNormKernel>,
    embed: Op<ElementwiseKernel>,
    embed_ar: Option<DraftTpAllReduce>,
    layer: DraftLayer,
    final_norm: Op<RmsNormKernel>,
    lm_head: Op<SingleGemmKernel>,
    markov: DsparkMarkovStepOp,
}

#[derive(Clone, Debug, Default)]
struct DraftStep {
    requests: u32,
    context_rows: u32,
    mean_context: u32,
}

impl DraftStage {
    fn build(
        name: &str,
        d: &ErgoDsparkCfg,
        parallel: &ErgoParallel,
        bridge: &PerfApiBridge,
    ) -> std::result::Result<Self, BuildError> {
        let tp = u32::from(parallel.tp_size);
        let g = parallel.gpu_name.as_str();
        let b = &parallel.backends;
        let p = format!("{name}.draft");
        let p = p.as_str();
        let lp = format!("{p}.layers");
        let l = lp.as_str();
        let div = |what: &str, v: u32| {
            if v % tp != 0 {
                return Err(fit_failed(format!(
                    "draft {what} {v} must divide by TP {tp}"
                )));
            }
            Ok(v / tp)
        };
        let heads = div("heads", d.num_attention_heads)?;
        let kv_heads = div("kv heads", d.num_key_value_heads)?;
        let inter = div("intermediate", d.intermediate_size)?;
        let vocab = div("vocab", d.vocab_size)?;
        let hd = d.head_dim;

        let has_tp = tp > 1;
        let attn_ar = if has_tp {
            Some(DraftTpAllReduce::build(
                l,
                "attn_all_reduce",
                parallel,
                d.hidden_size,
                bridge,
            )?)
        } else {
            None
        };
        let mlp_ar = if has_tp {
            Some(DraftTpAllReduce::build(
                l,
                "mlp_all_reduce",
                parallel,
                d.hidden_size,
                bridge,
            )?)
        } else {
            None
        };
        let embed_ar = if has_tp {
            Some(DraftTpAllReduce::build(
                p,
                "embedding_all_reduce",
                parallel,
                d.hidden_size,
                bridge,
            )?)
        } else {
            None
        };

        let layer = DraftLayer {
            in_norm: atomic(
                l,
                "input_norm",
                norm(b, g, d.hidden_size),
                RmsNormKernel::build,
                bridge,
            )?,
            ctx_kv: atomic(
                l,
                "context_kv",
                gemm(&b.bf16_gemm, g, 2 * kv_heads * hd, d.hidden_size),
                SingleGemmKernel::build,
                bridge,
            )?,
            ctx_kv_store: atomic(
                l,
                "context_kv_store",
                ew(b, g, 4 * kv_heads * hd, 4 * kv_heads * hd),
                ElementwiseKernel::build,
                bridge,
            )?,
            qkv: atomic(
                l,
                "qkv_proj",
                gemm(&b.bf16_gemm, g, (heads + 2 * kv_heads) * hd, d.hidden_size),
                SingleGemmKernel::build,
                bridge,
            )?,
            qk_norm_rope: atomic(
                l,
                "qk_norm_rope",
                ew(
                    b,
                    g,
                    2 * (heads + kv_heads) * hd,
                    2 * (heads + kv_heads) * hd,
                ),
                ElementwiseKernel::build,
                bridge,
            )?,
            attention: atomic(
                l,
                "attention",
                FlashinferAttnRectKernelConfig {
                    backends: b.draft_attn.clone(),
                    gpu_name: g.to_string(),
                    num_qo_heads: heads.into(),
                    num_kv_heads: kv_heads.into(),
                    head_dim: hd.into(),
                    q_dtype: DType::Bf16,
                    kv_dtype: DType::Bf16,
                    o_dtype: DType::Bf16,
                },
                FlashinferAttnRectKernel::build,
                bridge,
            )?,
            o_proj: atomic(
                l,
                "o_proj",
                gemm(&b.bf16_gemm, g, d.hidden_size, heads * hd),
                SingleGemmKernel::build,
                bridge,
            )?,
            attn_ar,
            post_norm: atomic(
                l,
                "post_norm",
                norm(b, g, d.hidden_size),
                RmsNormKernel::build,
                bridge,
            )?,
            gate_up: atomic(
                l,
                "gate_up",
                gemm(&b.bf16_gemm, g, 2 * inter, d.hidden_size),
                SingleGemmKernel::build,
                bridge,
            )?,
            act: atomic(
                l,
                "silu_and_mul",
                SiluAndMulKernelConfig {
                    backends: b.act.clone(),
                    gpu_name: g.to_string(),
                    hidden_dim: inter.into(),
                    dtype: DType::Bf16,
                },
                SiluAndMulKernel::build,
                bridge,
            )?,
            down: atomic(
                l,
                "down",
                gemm(&b.bf16_gemm, g, d.hidden_size, inter),
                SingleGemmKernel::build,
                bridge,
            )?,
            mlp_ar,
        };

        Ok(Self {
            num_layers: d.num_hidden_layers,
            block: d.block_size,
            window: d.sliding_window,
            draft_tokens: parallel.draft_tokens,
            fc: atomic(
                p,
                "fc",
                gemm(
                    &b.bf16_gemm,
                    g,
                    d.hidden_size,
                    d.num_aux_layers * d.hidden_size,
                ),
                SingleGemmKernel::build,
                bridge,
            )?,
            hidden_norm: atomic(
                p,
                "hidden_norm",
                norm(b, g, d.hidden_size),
                RmsNormKernel::build,
                bridge,
            )?,
            embed: atomic(
                p,
                "mask_embedding",
                ew(b, g, 2 * d.hidden_size, 2 * d.hidden_size),
                ElementwiseKernel::build,
                bridge,
            )?,
            embed_ar,
            layer,
            final_norm: atomic(
                p,
                "final_norm",
                norm(b, g, d.hidden_size),
                RmsNormKernel::build,
                bridge,
            )?,
            lm_head: atomic(
                p,
                "lm_head",
                gemm(&b.bf16_gemm, g, vocab, d.hidden_size),
                SingleGemmKernel::build,
                bridge,
            )?,
            markov: DsparkMarkovStepOp::build(
                format!("{p}.markov"),
                DsparkMarkovStepConfig {
                    gpu_name: g.to_string(),
                    vocab_size: d.vocab_size,
                    markov_rank: d.markov_rank,
                    gemm_backends: b.bf16_gemm.clone(),
                    elementwise_backends: b.elementwise.clone(),
                },
                bridge,
            )?,
        })
    }

    fn compile(&self, b: &mut CostTreeBuilder) -> CostNode {
        let mut children = vec![
            self.fc.compile(b),
            self.hidden_norm.compile(b),
            self.embed.compile(b),
        ];
        if let Some(ar) = &self.embed_ar {
            children.push(ar.compile(b));
        }
        let l = &self.layer;
        let mut layer_children = vec![
            l.in_norm.compile(b),
            l.ctx_kv.compile(b),
            l.ctx_kv_store.compile(b),
            l.qkv.compile(b),
            l.qk_norm_rope.compile(b),
            l.attention.compile(b),
            l.o_proj.compile(b),
        ];
        if let Some(ar) = &l.attn_ar {
            layer_children.push(ar.compile(b));
        }
        layer_children.extend([
            l.post_norm.compile(b),
            l.gate_up.compile(b),
            l.act.compile(b),
            l.down.compile(b),
        ]);
        if let Some(ar) = &l.mlp_ar {
            layer_children.push(ar.compile(b));
        }
        let layer = CostNode::Sum(layer_children);
        children.extend([
            CostNode::Scale {
                n: self.num_layers,
                child: Box::new(layer),
            },
            self.final_norm.compile(b),
            self.lm_head.compile(b),
            CostNode::Scale {
                n: self.draft_tokens,
                child: Box::new(self.markov.compile(b)),
            },
        ]);
        CostNode::Labeled {
            label: format!(
                "draft [{} SWA-{} BF16 layers, block {}, {} Markov steps]",
                self.num_layers, self.window, self.block, self.draft_tokens
            ),
            child: Box::new(CostNode::Sum(children)),
        }
    }

    fn eval(&self, step: &DraftStep, ev: &mut Evaluator) {
        let r = step.requests;
        let q = r * self.block;
        let ctx = step.context_rows;
        let zero_q = q == 0;
        let zero_ctx = ctx == 0;

        push(&self.fc, SingleGemmKernelInput { m: ctx }, zero_ctx, ev);
        push(
            &self.hidden_norm,
            RmsNormKernelInput { m: ctx },
            zero_ctx,
            ev,
        );
        push(
            &self.embed,
            ElementwiseKernelInput { num_tokens: q },
            zero_q,
            ev,
        );
        if let Some(ar) = &self.embed_ar {
            ar.eval(q, ev);
        }

        let l = &self.layer;
        push(&l.in_norm, RmsNormKernelInput { m: q }, zero_q, ev);
        push(&l.ctx_kv, SingleGemmKernelInput { m: ctx }, zero_ctx, ev);
        push(
            &l.ctx_kv_store,
            ElementwiseKernelInput { num_tokens: ctx },
            zero_ctx,
            ev,
        );
        push(&l.qkv, SingleGemmKernelInput { m: q }, zero_q, ev);
        push(
            &l.qk_norm_rope,
            ElementwiseKernelInput { num_tokens: q },
            zero_q,
            ev,
        );
        let kv_len = if zero_q {
            0
        } else {
            step.mean_context
                .min(self.window)
                .saturating_add(self.block)
        };
        push(
            &l.attention,
            FlashinferAttnRectKernelInput {
                q_len: self.block,
                kv_len,
                num_requests: r,
            },
            zero_q,
            ev,
        );
        push(&l.o_proj, SingleGemmKernelInput { m: q }, zero_q, ev);
        if let Some(ar) = &l.attn_ar {
            ar.eval(q, ev);
        }

        push(&l.post_norm, RmsNormKernelInput { m: q }, zero_q, ev);
        push(&l.gate_up, SingleGemmKernelInput { m: q }, zero_q, ev);
        push(&l.act, SiluAndMulKernelInput { num_tokens: q }, zero_q, ev);
        push(&l.down, SingleGemmKernelInput { m: q }, zero_q, ev);
        if let Some(ar) = &l.mlp_ar {
            ar.eval(q, ev);
        }

        push(&self.final_norm, RmsNormKernelInput { m: q }, zero_q, ev);
        push(&self.lm_head, SingleGemmKernelInput { m: q }, zero_q, ev);
        self.markov
            .eval(&DsparkMarkovStepInput { num_requests: r }, ev);
    }
}

// ---------------------------------------------------------------------------
// L4 Model

pub struct ErgoModel {
    name: String,
    parallel: ErgoParallel,
    num_swa_moe_layers: u32,
    num_global_moe_layers: u32,
    num_aux_layers: u32,
    // Prologue
    embed_lookup: Op<ElementwiseKernel>,
    embed_rs: Option<Op<MoeEpReduceScatterKernel>>,
    l0_in_norm: Op<RmsNormKernel>,
    // Layer 0 (SWA-512 + Dense ReLU² MLP)
    l0_attn: ErgoAttnTpWorklet,
    l0_dense_mlp: ErgoDenseMlpTpWorklet,
    // Layers 1..63 (47 SWA-512 + MegaMoE, 16 Global NoPE + MegaMoE)
    swa_moe_attn: ErgoAttnTpWorklet,
    swa_moe_ffn: ErgoMegaMoeEpWorklet,
    global_moe_attn: ErgoAttnTpWorklet,
    global_moe_ffn: ErgoMegaMoeEpWorklet,
    // DSpark target hidden-state gather (5 layers; None when tp == 1 or non-speculative)
    aux_gather: Option<Op<RowAllGatherKernel>>,
    // Epilogue (final SP gather + LM head + batch-sharded sampling)
    final_ag: Option<Op<RowAllGatherKernel>>,
    lm_head: Op<SingleGemmKernel>,
    batch_sharded_all_to_all: Option<Op<ElementwiseKernel>>,
    batch_sharded_sample: Op<ElementwiseKernel>,
    batch_sharded_gather: Option<Op<ElementwiseKernel>>,
    // Draft (DSpark; None for non-speculative Ergo)
    draft: Option<DraftStage>,
    // Replicated residual (SGLang, `sequence_parallel = false`): the TP all-reduces
    // that end each sublayer. All None under sequence parallelism.
    tp_ar: Option<ReplicatedAllReduces>,
    // Cached cost tree & KV layout
    cost_flat: Vec<FlatCostNode>,
    n_slots: usize,
    kv_cache_layout: KvCacheLayout,
}

/// Non-speculative Ergo (`k=0`, `IterwiseUnifiedModel`): shares the exact
/// target graph of [`ErgoModel`] with `decode_q_len = 1`, no DSpark draft stage,
/// no aux hidden-state gathers, and a 2-part KV cache layout (`target_global` +
/// `target_swa`).
pub struct ErgoNoSpecModel(ErgoModel);

#[derive(Clone, Debug)]
struct GroupStep {
    num_tokens: u32,
    padded_tokens: u32,
    shard_tokens: u32,
    decode_kv_lens: Vec<u32>,
    prefill_chunks: Vec<(u32, u32)>,
    logits_rows: u32,
    requests: u32,
    draft: DraftStep,
}

#[derive(Clone, Debug)]
struct MultiStep {
    groups: Vec<GroupStep>,
    /// Synchronized per-rank token shard across all `ep = tp * dp` ranks for
    /// MegaMoE (`max_g(padded_tokens_g) / tp`).
    ep_shard_tokens: u32,
}

/// Pool 0 KV cache layout matching live `8×B200` capture (`c8192_pw`):
/// - `target_global`: 16 layers × 2 × 8 KV heads × 128 × 1B FP8, sharded(TP)
/// - `target_swa`: 48 layers × 2 × 8 KV heads × 128 × 2B BF16, window 512, sharded(TP)
///
/// Live vLLM `--draft-kv-pool` isolates the 5 DSpark draft layers in separate
/// Pool 1 (`7.61 GiB/GPU`), outside Pool 0's `50.00 GiB/GPU` budget, so
/// [`kv_cache_layout`] adds `dspark_draft`, stored in its own pool and never
/// charged against Pool 0.
/// `fixed_device_bytes` reserves ONLY 1 Pool 0 null block (`256 KiB/GPU * tp`),
/// and `block_tokens = 32` matches vLLM Pool 0's `256 KiB/block/GPU` geometry.
pub fn kv_cache_layout_for(model: &ErgoModelCfg, tp_size: u16) -> KvCacheLayout {
    let tp = u32::from(tp_size);
    let global_bpt = u64::from(model.num_global_layers())
        * 2
        * u64::from(model.num_key_value_heads)
        * u64::from(model.head_dim); // FP8 = 1 B/elem
    let swa_bpt = u64::from(model.num_swa_layers())
        * 2
        * u64::from(model.num_key_value_heads)
        * u64::from(model.head_dim)
        * 2; // BF16 = 2 B/elem (`kv_cache_dtype_skip_layers = ["sliding_window"]`)

    KvCacheLayout::new()
        .with_part(
            KvCachePart::per_token("target_global", global_bpt, KvPrecision::FP8_E4M3).sharded(tp),
        )
        .with_part(
            KvCachePart::sliding_window(
                "target_swa",
                model.local_attention_window,
                swa_bpt,
                KvPrecision::BF16,
            )
            .sharded(tp),
        )
        .with_engine(EngineOverhead {
            block_tokens: Some(KV_BLOCK_TOKENS),
            fixed_device_bytes: POOL0_NULL_BLOCK_BYTES_PER_GPU * u64::from(tp),
        })
}

/// [`kv_cache_layout_for`] plus the DSpark draft's KV: `num_hidden_layers`
/// BF16 sliding-window GQA layers, KV heads split by TP. vLLM
/// `--draft-kv-pool` keeps it in Pool 1, a pool of its own, so it is stored
/// in [`PartStorage::OwnPool`] and never charged against Pool 0.
pub fn kv_cache_layout(model: &ErgoModelCfg, draft: &ErgoDsparkCfg, tp_size: u16) -> KvCacheLayout {
    let draft_bpt = u64::from(draft.num_hidden_layers)
        * 2
        * u64::from(draft.num_key_value_heads)
        * u64::from(draft.head_dim)
        * 2; // BF16 = 2 B/elem
    kv_cache_layout_for(model, tp_size).with_part(
        KvCachePart::sliding_window(
            "dspark_draft",
            draft.sliding_window,
            draft_bpt,
            KvPrecision::BF16,
        )
        .held_by(ModelRole::Draft)
        .stored_in(PartStorage::OwnPool)
        .sharded(u32::from(tp_size)),
    )
}

pub fn kv_cache_layout_nospec(model: &ErgoModelCfg, tp_size: u16) -> KvCacheLayout {
    kv_cache_layout_for(model, tp_size)
}

pub fn build(
    name: String,
    model: &ErgoModelCfg,
    draft_cfg: &ErgoDsparkCfg,
    parallel: ErgoParallel,
    demand: &ExpertDemand,
    bridge: &PerfApiBridge,
) -> std::result::Result<ErgoModel, BuildError> {
    build_inner(name, model, Some(draft_cfg), parallel, demand, bridge)
}

pub fn build_nospec(
    name: String,
    model: &ErgoModelCfg,
    mut parallel: ErgoParallel,
    demand: &ExpertDemand,
    bridge: &PerfApiBridge,
) -> std::result::Result<ErgoNoSpecModel, BuildError> {
    if parallel.draft_tokens != 0 {
        return Err(fit_failed(format!(
            "non-speculative Ergo requires draft_tokens == 0, got {}",
            parallel.draft_tokens
        )));
    }
    parallel.draft_tokens = 0;
    build_inner(name, model, None, parallel, demand, bridge).map(ErgoNoSpecModel)
}

fn build_inner(
    name: String,
    model: &ErgoModelCfg,
    draft_cfg: Option<&ErgoDsparkCfg>,
    parallel: ErgoParallel,
    demand: &ExpertDemand,
    bridge: &PerfApiBridge,
) -> std::result::Result<ErgoModel, BuildError> {
    let tp = u32::from(parallel.tp_size);
    let dp = u32::from(parallel.dp_size);
    let ep = u32::from(parallel.ep_size());
    if tp == 0 || dp == 0 {
        return Err(fit_failed(format!(
            "tp_size ({tp}) and dp_size ({dp}) must be >= 1"
        )));
    }
    if model.num_attention_heads % tp != 0 || model.num_key_value_heads % tp != 0 {
        return Err(fit_failed(format!(
            "target heads ({}/{}) must divide by TP {tp}",
            model.num_attention_heads, model.num_key_value_heads
        )));
    }
    if model.vocab_size % tp != 0 {
        return Err(fit_failed(format!(
            "vocab_size {} must divide by TP {tp}",
            model.vocab_size
        )));
    }
    if model.first_dense_intermediate_size % tp != 0 {
        return Err(fit_failed(format!(
            "first_dense_intermediate_size {} must divide by TP {tp}",
            model.first_dense_intermediate_size
        )));
    }
    if model.num_experts % ep != 0 {
        return Err(fit_failed(format!(
            "num_experts {} must divide by EP {ep} (tp={tp}, dp={dp})",
            model.num_experts
        )));
    }
    let has_tp = tp > 1;
    // Sequence-parallel collectives exist only under vLLM's SP residual; SGLang's
    // replicated residual replaces them with TP all-reduces (`tp_ar`).
    let sp = has_tp && parallel.sequence_parallel;
    let replicated = has_tp && !parallel.sequence_parallel;
    if replicated && dp != 1 {
        return Err(fit_failed(format!(
            "residual = replicated models SGLang TP{tp} with all-reduce EP; dp_size must be 1, got {dp}"
        )));
    }

    let g = parallel.gpu_name.as_str();
    let b = &parallel.backends;
    let h = model.hidden_size;
    let max_total = parallel.max_step_rows().div_ceil(tp) * tp;
    let max_per_rank = max_total / tp;
    let decode_q_len = if draft_cfg.is_some() {
        parallel.draft_tokens + 1
    } else {
        1
    };

    // Prologue
    let pro = format!("{name}.prologue");
    let embed_lookup = atomic(
        &pro,
        "embed_lookup",
        ew(b, g, 8 + 4 * h, 4 * h),
        ElementwiseKernel::build,
        bridge,
    )?;
    let embed_rs = if sp {
        Some(atomic(
            &pro,
            "embed_rs",
            MoeEpReduceScatterKernelConfig {
                backends: b.sp_collective.clone(),
                gpu_name: g.to_string(),
                num_gpus: tp,
                hidden_size: h.into(),
                dtype: DType::Bf16,
                fabric: Fabric::Nvlink.as_str().to_string(),
                max_total_tokens: max_total,
                extra_total_tokens: Vec::new(),
            },
            MoeEpReduceScatterKernel::build,
            bridge,
        )?)
    } else {
        None
    };
    let l0_in_norm = atomic(
        &pro,
        "l0_in_norm",
        norm(b, g, h),
        RmsNormKernel::build,
        bridge,
    )?;

    // Worklet configs
    let attn_cfg = |sliding_window: Option<u32>| ErgoAttnTpWorkletConfig {
        gpu_name: g.to_string(),
        tp_size: tp,
        hidden_size: h,
        num_qo_heads: model.num_attention_heads,
        num_kv_heads: model.num_key_value_heads,
        head_dim: model.head_dim,
        sliding_window,
        decode_q_len,
        kv_block_size: KV_BLOCK_TOKENS,
        max_total_tokens: max_total,
        sequence_parallel: parallel.sequence_parallel,
        prefill_attn_time_scale: parallel.prefill_attn_time_scale,
        fused_ag_min_rows: parallel.fused_ag_min_rows,
        fused_rs_min_rows: parallel.fused_rs_min_rows,
        gemm_backends: b.bf16_gemm.clone(),
        elementwise_backends: b.elementwise.clone(),
        sp_collective_backends: b.sp_collective.clone(),
        fused_ag_backends: b.fused_ag_gemm.clone(),
        fused_rs_backends: b.cute_gemm_rs.clone(),
        attn_backends: b.trtllm_attn.clone(),
        kv_append_backends: b.kv_append.clone(),
        sandwich_norm_backends: b.sandwich_norm.clone(),
    };
    let moe_cfg = ErgoMegaMoeEpWorkletConfig {
        gpu_name: g.to_string(),
        ep_size: ep,
        hidden_size: h,
        moe_intermediate_size: model.moe_intermediate_size,
        shared_intermediate_size: model.shared_intermediate_size,
        num_experts: model.num_experts,
        top_k: model.num_experts_per_tok,
        max_tokens_per_rank: max_per_rank,
        expert_demand: demand.clone(),
        placement: SlotPlacement::Contiguous,
        router_backends: b.router_gemm.clone(),
        topk_backends: b.topk.clone(),
        mega_moe_backends: b.mega_moe.clone(),
        sandwich_norm_backends: b.sandwich_norm.clone(),
    };

    // Layer 0 (SWA-512 + Dense ReLU² MLP)
    let l0_attn = ErgoAttnTpWorklet::build(
        format!("{name}.layer_0.attn"),
        ErgoAttnTpWorklet::resolve_config(&attn_cfg(Some(model.local_attention_window))),
        bridge,
    )?;
    let l0_dense_mlp = ErgoDenseMlpTpWorklet::build(
        format!("{name}.layer_0.dense_mlp"),
        ErgoDenseMlpTpWorklet::resolve_config(&ErgoDenseMlpTpWorkletConfig {
            gpu_name: g.to_string(),
            tp_size: tp,
            hidden_size: h,
            intermediate_size: model.first_dense_intermediate_size,
            max_total_tokens: max_total,
            sequence_parallel: parallel.sequence_parallel,
            gemm_backends: b.bf16_gemm.clone(),
            elementwise_backends: b.elementwise.clone(),
            sp_collective_backends: b.sp_collective.clone(),
            sandwich_norm_backends: b.sandwich_norm.clone(),
        }),
        bridge,
    )?;

    // SWA MoE layers (47)
    let swa_moe_attn = ErgoAttnTpWorklet::build(
        format!("{name}.swa_moe_layers.attn"),
        ErgoAttnTpWorklet::resolve_config(&attn_cfg(Some(model.local_attention_window))),
        bridge,
    )?;
    let swa_moe_ffn = ErgoMegaMoeEpWorklet::build(
        format!("{name}.swa_moe_layers.mega_moe"),
        ErgoMegaMoeEpWorklet::resolve_config(&moe_cfg),
        bridge,
    )?;

    // Global MoE layers (16)
    let global_moe_attn = ErgoAttnTpWorklet::build(
        format!("{name}.global_moe_layers.attn"),
        ErgoAttnTpWorklet::resolve_config(&attn_cfg(None)),
        bridge,
    )?;
    let global_moe_ffn = ErgoMegaMoeEpWorklet::build(
        format!("{name}.global_moe_layers.mega_moe"),
        ErgoMegaMoeEpWorklet::resolve_config(&moe_cfg),
        bridge,
    )?;

    // Aux hidden-state gathers (5 target layers for DSpark; omitted if tp == 1 or non-speculative)
    let aux_gather = if sp && draft_cfg.is_some() {
        Some(atomic(
            &name,
            "aux_gather.row_all_gather",
            RowAllGatherKernelConfig {
                backends: b.sp_collective.clone(),
                gpu_name: g.to_string(),
                num_gpus: tp,
                hidden_size: h.into(),
                dtype: DType::Bf16,
                fabric: Fabric::Nvlink.as_str().to_string(),
                max_total_tokens: max_total,
            },
            RowAllGatherKernel::build,
            bridge,
        )?)
    } else {
        None
    };

    // Epilogue (final SP gather + LM head + batch-sharded sampling)
    let epi = format!("{name}.epilogue");
    let final_ag = if sp {
        Some(atomic(
            &epi,
            "final_ag",
            RowAllGatherKernelConfig {
                backends: b.sp_collective.clone(),
                gpu_name: g.to_string(),
                num_gpus: tp,
                hidden_size: h.into(),
                dtype: DType::Bf16,
                fabric: Fabric::Nvlink.as_str().to_string(),
                max_total_tokens: max_total,
            },
            RowAllGatherKernel::build,
            bridge,
        )?)
    } else {
        None
    };
    let vocab_shard = model.vocab_size / tp;
    let lm_head = atomic(
        &epi,
        "lm_head",
        gemm(&b.bf16_gemm, g, vocab_shard, h),
        SingleGemmKernel::build,
        bridge,
    )?;
    // Batch-sharded sampling: All-to-All swaps [L, V/tp] -> [L/tp, V] BF16,
    // local rejection/greedy sampling over [L/tp, V], tiny int64 token ID gather.
    // At tp == 1, logits are already local [L, V] so All-to-All and gather are skipped.
    let batch_sharded_all_to_all = if has_tp {
        Some(atomic(
            &epi,
            "batch_sharded_all_to_all",
            ew(b, g, 2 * vocab_shard, 2 * vocab_shard),
            ElementwiseKernel::build,
            bridge,
        )?)
    } else {
        None
    };
    let batch_sharded_sample = atomic(
        &epi,
        "batch_sharded_sample",
        ElementwiseKernelConfig {
            backends: vec!["torch_vllm"],
            gpu_name: g.to_string(),
            input_bytes_per_token: (2 * model.vocab_size).into(),
            output_bytes_per_token: 8.into(),
        },
        ElementwiseKernel::build,
        bridge,
    )?;
    let batch_sharded_gather = if has_tp {
        Some(atomic(
            &epi,
            "batch_sharded_gather",
            ew(b, g, 8 * (decode_q_len + 2), 8 * (decode_q_len + 2)),
            ElementwiseKernel::build,
            bridge,
        )?)
    } else {
        None
    };

    let draft = match draft_cfg {
        Some(d) => Some(DraftStage::build(&name, d, &parallel, bridge)?),
        None => None,
    };
    let tp_ar = if replicated {
        // The draft's all-reduces keep vLLM's pricing: the DB's two-shot rows do not cover its hidden size.
        let ar = |prefix: &str, suffix: &str| {
            SglangTpAllReduce::build(&format!("{name}.{prefix}"), suffix, &parallel, h, bridge)
        };
        Some(ReplicatedAllReduces {
            embed: ar("prologue", "embed_ar")?,
            l0_attn: ar("layer_0.attn", "wo_ar")?,
            l0_mlp: ar("layer_0.dense_mlp", "down_ar")?,
            swa_attn: ar("swa_moe_layers.attn", "wo_ar")?,
            swa_moe_a: ar("swa_moe_layers.moe", "shared_or_packed_ar")?,
            swa_moe_b: ar("swa_moe_layers.moe", "routed_ar")?,
            global_attn: ar("global_moe_layers.attn", "wo_ar")?,
            global_moe_a: ar("global_moe_layers.moe", "shared_or_packed_ar")?,
            global_moe_b: ar("global_moe_layers.moe", "routed_ar")?,
            swa_shared_norm: atomic(
                &format!("{name}.swa_moe_layers.moe"),
                "shared_out_norm",
                norm(b, g, h),
                RmsNormKernel::build,
                bridge,
            )?,
            global_shared_norm: atomic(
                &format!("{name}.global_moe_layers.moe"),
                "shared_out_norm",
                norm(b, g, h),
                RmsNormKernel::build,
                bridge,
            )?,
        })
    } else {
        None
    };
    let num_aux_layers = draft_cfg.map_or(0, |d| d.num_aux_layers);
    let kv_layout = match draft_cfg {
        Some(d) => kv_cache_layout(model, d, parallel.tp_size),
        None => kv_cache_layout_nospec(model, parallel.tp_size),
    };

    let mut out = ErgoModel {
        name,
        parallel,
        num_swa_moe_layers: model.num_swa_moe_layers(),
        num_global_moe_layers: model.num_global_layers(),
        num_aux_layers,
        embed_lookup,
        embed_rs,
        l0_in_norm,
        l0_attn,
        l0_dense_mlp,
        swa_moe_attn,
        swa_moe_ffn,
        global_moe_attn,
        global_moe_ffn,
        aux_gather,
        final_ag,
        lm_head,
        batch_sharded_all_to_all,
        batch_sharded_sample,
        batch_sharded_gather,
        draft,
        tp_ar,
        cost_flat: Vec::new(),
        n_slots: 0,
        kv_cache_layout: kv_layout,
    };
    let tree = out.cost_tree();
    out.n_slots = tree.n_slots();
    out.cost_flat = tree.flatten();
    Ok(out)
}

impl ErgoModel {
    /// Rows a rank's residual-stream ops (norms, the router) run on: its
    /// `cdiv(T, tp)` shard under sequence parallelism, all `T` when replicated.
    fn residual_rows(&self, g: &GroupStep) -> u32 {
        if self.tp_ar.is_some() {
            g.num_tokens
        } else {
            g.shard_tokens
        }
    }

    fn dp_max(
        &self,
        b: &mut CostTreeBuilder,
        mut f: impl FnMut(&mut CostTreeBuilder) -> CostNode,
    ) -> CostNode {
        if self.parallel.dp_size == 1 {
            f(b)
        } else {
            let children = (0..self.parallel.dp_size).map(|_| f(b)).collect();
            CostNode::Max {
                overlap: 1.0,
                children,
            }
        }
    }

    pub fn cost_tree(&self) -> CostTree {
        let mut b = CostTreeBuilder::new();
        let prologue = self.dp_max(&mut b, |b| {
            let mut ch = vec![self.embed_lookup.compile(b)];
            if let Some(rs) = &self.embed_rs {
                ch.push(rs.compile(b));
            }
            if let Some(ar) = &self.tp_ar {
                ch.push(ar.embed.compile(b));
            }
            ch.push(self.l0_in_norm.compile(b));
            CostNode::Labeled {
                label: "prologue".to_string(),
                child: Box::new(CostNode::Sum(ch)),
            }
        });
        let layer_0 = self.dp_max(&mut b, |b| {
            let mut ch = vec![self.l0_attn.compile(b)];
            if let Some(ar) = &self.tp_ar {
                ch.push(ar.l0_attn.compile(b));
            }
            ch.push(self.l0_dense_mlp.compile(b));
            if let Some(ar) = &self.tp_ar {
                ch.push(ar.l0_mlp.compile(b));
            }
            CostNode::Labeled {
                label: "layer_0 [SWA-512 + Dense ReLU2 MLP]".to_string(),
                child: Box::new(CostNode::Sum(ch)),
            }
        });
        let swa_moe_layers = CostNode::Labeled {
            label: format!(
                "swa_moe_layers [x{} SWA-512 + MegaMoE]",
                self.num_swa_moe_layers
            ),
            child: Box::new(CostNode::Scale {
                n: self.num_swa_moe_layers,
                child: Box::new(CostNode::Sum({
                    let mut ch = vec![self.dp_max(&mut b, |b| self.swa_moe_attn.compile(b))];
                    if let Some(ar) = &self.tp_ar {
                        ch.push(ar.swa_attn.compile(&mut b));
                    }
                    ch.push(self.swa_moe_ffn.compile(&mut b));
                    if let Some(ar) = &self.tp_ar {
                        ch.push(ar.swa_moe_a.compile(&mut b));
                        ch.push(ar.swa_moe_b.compile(&mut b));
                        ch.push(ar.swa_shared_norm.compile(&mut b));
                    }
                    ch
                })),
            }),
        };
        let global_moe_layers = CostNode::Labeled {
            label: format!(
                "global_moe_layers [x{} Global NoPE + MegaMoE]",
                self.num_global_moe_layers
            ),
            child: Box::new(CostNode::Scale {
                n: self.num_global_moe_layers,
                child: Box::new(CostNode::Sum({
                    let mut ch = vec![self.dp_max(&mut b, |b| self.global_moe_attn.compile(b))];
                    if let Some(ar) = &self.tp_ar {
                        ch.push(ar.global_attn.compile(&mut b));
                    }
                    ch.push(self.global_moe_ffn.compile(&mut b));
                    if let Some(ar) = &self.tp_ar {
                        ch.push(ar.global_moe_a.compile(&mut b));
                        ch.push(ar.global_moe_b.compile(&mut b));
                        ch.push(ar.global_shared_norm.compile(&mut b));
                    }
                    ch
                })),
            }),
        };
        let mut top = vec![prologue, layer_0, swa_moe_layers, global_moe_layers];
        if let Some(aux) = &self.aux_gather {
            let aux_node = self.dp_max(&mut b, |b| CostNode::Labeled {
                label: format!("aux_gather [x{} DSpark target layers]", self.num_aux_layers),
                child: Box::new(CostNode::Scale {
                    n: self.num_aux_layers,
                    child: Box::new(aux.compile(b)),
                }),
            });
            top.push(aux_node);
        }
        let epilogue = self.dp_max(&mut b, |b| {
            let mut ch = Vec::with_capacity(5);
            if let Some(ag) = &self.final_ag {
                ch.push(ag.compile(b));
            }
            ch.push(self.lm_head.compile(b));
            if let Some(a2a) = &self.batch_sharded_all_to_all {
                ch.push(a2a.compile(b));
            }
            ch.push(self.batch_sharded_sample.compile(b));
            if let Some(g) = &self.batch_sharded_gather {
                ch.push(g.compile(b));
            }
            CostNode::Labeled {
                label: "epilogue [batch-sharded sampling]".to_string(),
                child: Box::new(CostNode::Sum(ch)),
            }
        });
        top.push(epilogue);
        if let Some(draft) = &self.draft {
            top.push(self.dp_max(&mut b, |b| draft.compile(b)));
        }

        let sp_tag = if self.parallel.tp_size > 1 && self.tp_ar.is_some() {
            "replicated + TP all-reduce"
        } else if self.parallel.tp_size > 1 {
            "SP"
        } else {
            "TP1"
        };
        let mode_tag = if self.draft.is_some() {
            format!("verify width {}", self.parallel.draft_tokens + 1)
        } else {
            "non-spec".to_string()
        };
        b.finish(CostNode::Labeled {
            label: format!(
                "{} (ErgoModel) [TP{} x DP{} / EP{}, {}; {}]",
                self.name,
                self.parallel.tp_size,
                self.parallel.dp_size,
                self.parallel.ep_size(),
                sp_tag,
                mode_tag,
            ),
            child: Box::new(CostNode::Sum(top)),
        })
    }

    fn normalize_spec(
        &self,
        input: &SpeculativeArchInput,
    ) -> std::result::Result<MultiStep, String> {
        let tp = u32::from(self.parallel.tp_size);
        let dp = usize::from(self.parallel.dp_size);
        if input.draft_tokens != self.parallel.draft_tokens {
            return Err(format!(
                "built for {} draft tokens, got {}",
                self.parallel.draft_tokens, input.draft_tokens
            ));
        }
        if input.groups.len() != dp {
            return Err(format!(
                "expected {} DP group(s), got {}",
                dp,
                input.groups.len()
            ));
        }
        let mut groups = Vec::with_capacity(dp);
        let mut max_raw = 0u32;
        let decode_q_len = 1 + self.parallel.draft_tokens;
        for group in &input.groups {
            let mut ctx_sum = 0u64;
            let mut prefill_tokens = 0u32;
            for &(prefix, append) in &group.prefill_chunk_pairs {
                if append == 0 {
                    return Err("a prefill chunk appends no tokens".into());
                }
                let context = prefix + append;
                if context > self.parallel.max_model_len {
                    return Err(format!("prefill context {context} exceeds max_model_len"));
                }
                prefill_tokens += append;
                ctx_sum += u64::from(context);
            }
            let (prefill_chunks, short_appends) = split_short_appends(&group.prefill_chunk_pairs);
            let mut decode_kv_lens =
                Vec::with_capacity(group.decode_requests.len() + short_appends.len());
            let mut decode_rows = 0u32;
            for d in &group.decode_requests {
                if d.kv_len == 0 || d.kv_len > self.parallel.max_model_len {
                    return Err(format!("decode context {} out of range", d.kv_len));
                }
                decode_kv_lens.push(d.kv_len);
                decode_rows += d.query_len;
                ctx_sum += u64::from(d.kv_len);
            }
            // Short extends (`append == 1 && prefix > 0`) run in the decode attention
            // kernel (vLLM `treat_short_extends_as_decodes=True`); clamp to `decode_q_len`
            // so the uniform-`q_len` verify decode kernel sees `max_kv_len >= q_len`.
            decode_kv_lens.extend(short_appends.into_iter().map(|ctx| ctx.max(decode_q_len)));
            let raw_tokens = prefill_tokens + decode_rows;
            if raw_tokens != group.batch_tokens {
                return Err(format!(
                    "batch_tokens {} != prefill+decode rows {raw_tokens}",
                    group.batch_tokens
                ));
            }
            max_raw = max_raw.max(raw_tokens);
            let num_tokens = graph_padded(&self.parallel.cudagraph_capture_sizes, raw_tokens);
            let shard_tokens = num_tokens.div_ceil(tp);
            let padded_tokens = shard_tokens * tp;
            let requests = group.request_count();
            let logits_rows = decode_rows + group.prefill_chunk_pairs.len() as u32;
            let mean_context = if requests == 0 {
                0
            } else {
                (ctx_sum / u64::from(requests)) as u32
            };
            groups.push(GroupStep {
                num_tokens,
                padded_tokens,
                shard_tokens,
                decode_kv_lens,
                prefill_chunks,
                logits_rows,
                requests,
                draft: DraftStep {
                    requests,
                    context_rows: raw_tokens,
                    mean_context,
                },
            });
        }
        if max_raw == 0 {
            return Err("an iteration must carry at least one token".into());
        }
        let ep_group_pad = graph_padded(&self.parallel.cudagraph_capture_sizes, max_raw);
        let ep_shard_tokens = ep_group_pad.div_ceil(tp);
        Ok(MultiStep {
            groups,
            ep_shard_tokens,
        })
    }

    fn normalize_unified(
        &self,
        input: &UnifiedArchInput,
    ) -> std::result::Result<MultiStep, String> {
        let tp = u32::from(self.parallel.tp_size);
        let dp = usize::from(self.parallel.dp_size);
        if input.groups.len() != dp {
            return Err(format!(
                "expected {} DP group(s), got {}",
                dp,
                input.groups.len()
            ));
        }
        let mut groups = Vec::with_capacity(dp);
        let mut max_raw = 0u32;
        for group in &input.groups {
            let mut prefill_tokens = 0u32;
            for &(prefix, append) in &group.prefill_chunk_pairs {
                if append == 0 {
                    return Err("a prefill chunk appends no tokens".into());
                }
                let context = prefix + append;
                if context > self.parallel.max_model_len {
                    return Err(format!("prefill context {context} exceeds max_model_len"));
                }
                prefill_tokens += append;
            }
            for &kv_len in &group.decode_kv_lens {
                if kv_len == 0 || kv_len > self.parallel.max_model_len {
                    return Err(format!("decode context {kv_len} out of range"));
                }
            }
            let (prefill_chunks, short_appends) = split_short_appends(&group.prefill_chunk_pairs);
            let mut decode_kv_lens =
                Vec::with_capacity(group.decode_kv_lens.len() + short_appends.len());
            decode_kv_lens.extend_from_slice(&group.decode_kv_lens);
            decode_kv_lens.extend(short_appends);
            let decode_rows = group.decode_kv_lens.len() as u32;
            let raw_tokens = prefill_tokens + decode_rows;
            if raw_tokens != group.batch_tokens {
                return Err(format!(
                    "batch_tokens {} != prefill+decode rows {raw_tokens}",
                    group.batch_tokens
                ));
            }
            max_raw = max_raw.max(raw_tokens);
            let num_tokens = graph_padded(&self.parallel.cudagraph_capture_sizes, raw_tokens);
            let shard_tokens = num_tokens.div_ceil(tp);
            let padded_tokens = shard_tokens * tp;
            let requests = group.request_count();
            let logits_rows = decode_rows + group.prefill_chunk_pairs.len() as u32;
            groups.push(GroupStep {
                num_tokens,
                padded_tokens,
                shard_tokens,
                decode_kv_lens,
                prefill_chunks,
                logits_rows,
                requests,
                draft: DraftStep::default(),
            });
        }
        if max_raw == 0 {
            return Err("an iteration must carry at least one token".into());
        }
        let ep_group_pad = graph_padded(&self.parallel.cudagraph_capture_sizes, max_raw);
        let ep_shard_tokens = ep_group_pad.div_ceil(tp);
        Ok(MultiStep {
            groups,
            ep_shard_tokens,
        })
    }

    fn eval_step(&self, step: MultiStep, ev: &mut Evaluator) {
        let tp = u32::from(self.parallel.tp_size);
        let tp_usize = usize::from(self.parallel.tp_size);
        let sp_coll = |shard: u32| MoeEpCollectiveKernelInput {
            per_rank_tokens: vec![shard; tp_usize],
        };

        // 1. Prologue (per DP group)
        for g in &step.groups {
            let zero = g.num_tokens == 0;
            push(
                &self.embed_lookup,
                ElementwiseKernelInput {
                    num_tokens: g.num_tokens,
                },
                zero,
                ev,
            );
            if let Some(rs) = &self.embed_rs {
                push(rs, sp_coll(g.shard_tokens), zero, ev);
            }
            if let Some(ar) = &self.tp_ar {
                ar.embed.eval(g.num_tokens, ev);
            }
            let rows = self.residual_rows(g);
            push(
                &self.l0_in_norm,
                RmsNormKernelInput { m: rows },
                rows == 0,
                ev,
            );
        }

        // Pre-build per-group attention / dense inputs
        let attn_inputs: Vec<ErgoAttnTpWorkletInput> = step
            .groups
            .iter()
            .map(|g| ErgoAttnTpWorkletInput {
                num_tokens: g.num_tokens,
                padded_tokens: g.padded_tokens,
                shard_tokens: self.residual_rows(g),
                decode_kv_lens: g.decode_kv_lens.clone(),
                prefill_chunks: g.prefill_chunks.clone(),
            })
            .collect();
        // Replicated (SGLang all-reduce EP, dp = 1): every rank routes all T rows
        // and runs its own experts on them -- priced as EP dispatch of cdiv(T, ep).
        let moe_in = match (&self.tp_ar, step.groups.first()) {
            (Some(_), Some(g)) => ErgoMegaMoeEpWorkletInput {
                shard_tokens: g.num_tokens,
                expert_tokens: Some(step.ep_shard_tokens),
            },
            _ => ErgoMegaMoeEpWorkletInput {
                shard_tokens: step.ep_shard_tokens,
                expert_tokens: None,
            },
        };
        let extend = step.groups.iter().any(|g| !g.prefill_chunks.is_empty());
        let total_rows: u32 = step.groups.iter().map(|g| g.num_tokens).sum();

        // 2. Layer 0 (per DP group: attn + dense MLP)
        for (g, attn_in) in step.groups.iter().zip(&attn_inputs) {
            self.l0_attn.eval(attn_in, ev);
            if let Some(ar) = &self.tp_ar {
                ar.l0_attn.eval(g.num_tokens, ev);
            }
            self.l0_dense_mlp.eval(
                &ErgoDenseMlpTpWorkletInput {
                    num_tokens: g.num_tokens,
                    padded_tokens: g.padded_tokens,
                    shard_tokens: self.residual_rows(g),
                },
                ev,
            );
            if let Some(ar) = &self.tp_ar {
                ar.l0_mlp.eval(g.num_tokens, ev);
            }
        }

        // 3. SWA MoE layers (x47): per-DP-group attn -> synchronized EP MegaMoE
        for attn_in in &attn_inputs {
            self.swa_moe_attn.eval(attn_in, ev);
        }
        if let Some(ar) = &self.tp_ar {
            ar.swa_attn.eval(total_rows, ev);
        }
        self.swa_moe_ffn.eval(&moe_in, ev);
        if let Some(ar) = &self.tp_ar {
            ReplicatedAllReduces::eval_moe(&ar.swa_moe_a, &ar.swa_moe_b, total_rows, extend, ev);
            push(
                &ar.swa_shared_norm,
                RmsNormKernelInput { m: total_rows },
                total_rows == 0,
                ev,
            );
        }

        // 4. Global MoE layers (x16): per-DP-group attn -> synchronized EP MegaMoE
        for attn_in in &attn_inputs {
            self.global_moe_attn.eval(attn_in, ev);
        }
        if let Some(ar) = &self.tp_ar {
            ar.global_attn.eval(total_rows, ev);
        }
        self.global_moe_ffn.eval(&moe_in, ev);
        if let Some(ar) = &self.tp_ar {
            ReplicatedAllReduces::eval_moe(
                &ar.global_moe_a,
                &ar.global_moe_b,
                total_rows,
                extend,
                ev,
            );
            push(
                &ar.global_shared_norm,
                RmsNormKernelInput { m: total_rows },
                total_rows == 0,
                ev,
            );
        }

        // 5. DSpark target hidden-state gathers (x5; per DP group, only when tp > 1 & speculative)
        if let Some(aux) = &self.aux_gather {
            for g in &step.groups {
                push(aux, sp_coll(g.shard_tokens), g.num_tokens == 0, ev);
            }
        }

        // 6. Epilogue (per DP group)
        for g in &step.groups {
            if let Some(ag) = &self.final_ag {
                push(ag, sp_coll(g.shard_tokens), g.num_tokens == 0, ev);
            }
            let l = g.logits_rows;
            let zero_l = l == 0;
            let local_l = l.div_ceil(tp);
            let local_r = if zero_l {
                0
            } else {
                g.requests.div_ceil(tp).max(1)
            };
            push(&self.lm_head, SingleGemmKernelInput { m: l }, zero_l, ev);
            if let Some(a2a) = &self.batch_sharded_all_to_all {
                push(a2a, ElementwiseKernelInput { num_tokens: l }, zero_l, ev);
            }
            push(
                &self.batch_sharded_sample,
                ElementwiseKernelInput {
                    num_tokens: local_l,
                },
                zero_l,
                ev,
            );
            if let Some(gather) = &self.batch_sharded_gather {
                push(
                    gather,
                    ElementwiseKernelInput {
                        num_tokens: local_r,
                    },
                    zero_l,
                    ev,
                );
            }
        }

        // 7. DSpark draft (per DP group, only when speculative)
        if let Some(draft) = &self.draft {
            for g in &step.groups {
                draft.eval(&g.draft, ev);
            }
        }
    }

    fn eval_checked_step(
        &self,
        step: MultiStep,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: Option<&mut Vec<SlotInput>>,
    ) -> LeafMetrics {
        slots.clear();
        slots.resize(self.n_slots, LeafMetrics::ZERO);
        let mut ev = match inputs {
            Some(inputs) => Evaluator::with_inputs(slots, inputs),
            None => Evaluator::new(slots),
        };
        self.eval_step(step, &mut ev);
        assert_eq!(
            ev.filled(),
            self.n_slots,
            "eval must fill every compiled slot"
        );
        drop(ev);
        CostTree::aggregate(&self.cost_flat, slots, scratch)
    }
}

impl SpeculativeUnifiedModel for ErgoModel {
    fn check_input(&self, batch: &SpeculativeArchInput) -> std::result::Result<(), String> {
        self.normalize_spec(batch).map(|_| ())
    }

    fn eval_speculative_iter(
        &self,
        batch: &SpeculativeArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
    ) -> LeafMetrics {
        let step = self
            .normalize_spec(batch)
            .unwrap_or_else(|reason| panic!("invalid ErgoModel input: {reason}"));
        self.eval_checked_step(step, slots, scratch, None)
    }

    fn eval_speculative_iter_with_inputs(
        &self,
        batch: &SpeculativeArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>,
    ) -> LeafMetrics {
        inputs.clear();
        let step = self
            .normalize_spec(batch)
            .unwrap_or_else(|reason| panic!("invalid ErgoModel input: {reason}"));
        let total = self.eval_checked_step(step, slots, scratch, Some(inputs));
        assert_eq!(
            inputs.len(),
            self.n_slots,
            "slot inputs must align with compiled slots"
        );
        total
    }

    fn cost_log_manifest(&self) -> CostManifest {
        self.cost_tree().manifest()
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }

    fn max_model_len(&self) -> u32 {
        self.parallel.max_model_len
    }

    fn gpus_per_replica(&self) -> u16 {
        self.parallel.ep_size()
    }

    fn num_attn_dp_groups(&self) -> u16 {
        self.parallel.dp_size
    }

    fn num_attn_shards(&self) -> u16 {
        self.parallel.tp_size
    }

    fn drafting_slots_per_request(&self) -> u32 {
        0
    }
}

impl ErgoNoSpecModel {
    pub fn cost_tree(&self) -> CostTree {
        self.0.cost_tree()
    }
}

impl IterwiseUnifiedModel for ErgoNoSpecModel {
    fn check_input(&self, batch: &UnifiedArchInput) -> std::result::Result<(), String> {
        self.0.normalize_unified(batch).map(|_| ())
    }

    fn eval_iter(
        &self,
        batch: &UnifiedArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
    ) -> LeafMetrics {
        let step = self
            .0
            .normalize_unified(batch)
            .unwrap_or_else(|reason| panic!("invalid ErgoNoSpecModel input: {reason}"));
        self.0.eval_checked_step(step, slots, scratch, None)
    }

    fn eval_iter_with_inputs(
        &self,
        batch: &UnifiedArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>,
    ) -> LeafMetrics {
        inputs.clear();
        let step = self
            .0
            .normalize_unified(batch)
            .unwrap_or_else(|reason| panic!("invalid ErgoNoSpecModel input: {reason}"));
        let total = self.0.eval_checked_step(step, slots, scratch, Some(inputs));
        assert_eq!(
            inputs.len(),
            self.0.n_slots,
            "slot inputs must align with compiled slots"
        );
        total
    }

    fn cost_log_manifest(&self) -> CostManifest {
        self.0.cost_tree().manifest()
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.0.kv_cache_layout.clone()
    }

    fn gpus_per_replica(&self) -> u16 {
        self.0.parallel.ep_size()
    }

    fn num_attn_dp_groups(&self) -> u16 {
        self.0.parallel.dp_size
    }

    fn num_attn_shards(&self) -> u16 {
        self.0.parallel.tp_size
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::contract::{SpeculativeArchGroupInput, SpeculativeDecodeInput};
    use crate::timing::routing::RoutingDistribution;
    use crate::worklet::split_balanced_decode;

    fn repo_root() -> &'static Path {
        Path::new(env!("CARGO_MANIFEST_DIR"))
    }

    fn load_target() -> ErgoModelCfg {
        ErgoModelCfg::from_json(&repo_root().join("model/config/ergo_mxfp4.json")).unwrap()
    }

    fn load_draft() -> ErgoDsparkCfg {
        ErgoDsparkCfg::from_json(&repo_root().join("model/config/ergo_dspark.json")).unwrap()
    }

    fn build_structure_model() -> ErgoModel {
        let m = load_target();
        let d = load_draft();
        let parallel = ErgoParallel {
            tp_size: 8,
            dp_size: 1,
            gpu_name: "NVIDIA B200".to_string(),
            ep_fabric: Fabric::Nvlink,
            max_model_len: 131_072,
            max_batch_tokens: 8192,
            cudagraph_capture_sizes: vec![],
            draft_tokens: 8,
            fused_ag_min_rows: DEFAULT_FUSED_AG_MIN_ROWS,
            fused_rs_min_rows: DEFAULT_FUSED_RS_MIN_ROWS,
            sequence_parallel: true,
            nccl_allreduce_time_scale: 1.0,
            prefill_attn_time_scale: 1.0,
            backends: ErgoBackends::default(),
        };
        let routing = RoutingDistribution::uniform(m.num_experts);
        let demand = ExpertDemand::popularity(&routing, m.num_moe_layers());
        let bridge = PerfApiBridge::structure_only();
        build("ergo".to_string(), &m, &d, parallel, &demand, &bridge).unwrap()
    }

    #[test]
    fn configs_parse_exact_ergo_and_dspark_geometry() {
        let m = load_target();
        assert_eq!(m.num_hidden_layers, 64);
        assert_eq!(m.num_dense_blocks, 1);
        assert_eq!(m.num_global_layers(), 16);
        assert_eq!(m.num_swa_layers(), 48);
        assert_eq!(m.num_swa_moe_layers(), 47);
        assert_eq!(m.num_moe_layers(), 63);
        assert_eq!(
            (
                m.hidden_size,
                m.num_attention_heads,
                m.num_key_value_heads,
                m.head_dim
            ),
            (8192, 64, 8, 128)
        );
        assert_eq!(
            (
                m.num_experts,
                m.num_experts_per_tok,
                m.moe_intermediate_size,
                m.shared_intermediate_size
            ),
            (256, 8, 4096, 8192)
        );

        let d = load_draft();
        assert_eq!(
            (d.num_hidden_layers, d.hidden_size, d.intermediate_size),
            (5, 8192, 16384)
        );
        assert_eq!(
            (d.num_attention_heads, d.num_key_value_heads, d.head_dim),
            (64, 8, 128)
        );
        assert_eq!(
            (
                d.sliding_window,
                d.block_size,
                d.num_aux_layers,
                d.markov_rank,
                d.vocab_size
            ),
            (32768, 8, 5, 256, 262144)
        );
    }

    #[test]
    fn per_gpu_weight_bytes_match_live_capture() {
        let m = load_target();
        let d = load_draft();
        let gib = (1u64 << 30) as f64;
        let target_gib = m.per_gpu_weight_bytes(8, 8) as f64 / gib;
        let draft_gib = d.per_gpu_weight_bytes(8) as f64 / gib;
        let total_gib = target_gib + draft_gib;
        assert!(
            (target_gib - 86.88).abs() < 0.6,
            "expected target weights ~86.88 GiB/GPU, got {target_gib:.2} GiB"
        );
        assert!(
            (draft_gib - 1.41).abs() < 0.15,
            "expected draft weights ~1.41 GiB/GPU (markov_w2 TP-sharded), got {draft_gib:.2} GiB"
        );
        assert!(
            (total_gib - 88.29).abs() < 0.6,
            "expected total weights ~88.29 GiB/GPU, got {total_gib:.2} GiB"
        );
    }

    #[test]
    fn kv_cache_layout_matches_swa_bf16_and_global_fp8() {
        let m = load_target();
        let d = load_draft();
        let layout = kv_cache_layout(&m, &d, 8);
        // Pool 0 holds target_global + target_swa only; dspark_draft is listed
        // but kept in its own Pool 1.
        assert_eq!(
            layout
                .pool_parts()
                .map(|part| part.name)
                .collect::<Vec<_>>(),
            ["target_global", "target_swa"]
        );
        let draft = &layout.parts[2];
        assert_eq!(draft.name, "dspark_draft");
        assert_eq!(draft.overhead.stored_in, PartStorage::OwnPool);
        // Global: 16 layers x 2 x 1 KV head/GPU x 128 x 1B = 4,096 B/tok/GPU
        assert_eq!(layout.parts[0].name, "target_global");
        assert_eq!(layout.parts[0].per_gpu_bytes_per_entry(), 4096.0);
        // SWA-512: 48 layers x 2 x 1 KV head/GPU x 128 x 2B BF16 = 24,576 B/tok/GPU
        assert_eq!(layout.parts[1].name, "target_swa");
        assert_eq!(layout.parts[1].per_gpu_bytes_per_entry(), 24_576.0);
        // Pool 0 page geometry: 32 tokens/block, 1 null block = 256 KiB/GPU * TP.
        assert_eq!(layout.engine.block_tokens, Some(32));
        assert_eq!(layout.engine.fixed_device_bytes, 262_144 * 8);

        // Non-speculative layout scales cleanly with TP.
        let nospec_tp1 = kv_cache_layout_nospec(&m, 1);
        assert_eq!(nospec_tp1.parts.len(), 2);
        assert_eq!(nospec_tp1.parts[0].per_gpu_bytes_per_entry(), 4096.0 * 8.0);
        assert_eq!(
            nospec_tp1.parts[1].per_gpu_bytes_per_entry(),
            24_576.0 * 8.0
        );
        assert_eq!(nospec_tp1.engine.block_tokens, Some(32));
        assert_eq!(nospec_tp1.engine.fixed_device_bytes, 262_144);
    }

    #[test]
    fn dp_layouts_and_tp1_zero_comm_build_and_eval() {
        let m = load_target();
        let d = load_draft();
        let routing = RoutingDistribution::uniform(m.num_experts);
        let demand = ExpertDemand::popularity(&routing, m.num_moe_layers());
        let bridge = PerfApiBridge::structure_only();

        for &(tp_size, dp_size) in &[(4u16, 2u16), (2, 4), (1, 8)] {
            let parallel = ErgoParallel {
                tp_size,
                dp_size,
                gpu_name: "NVIDIA B200".to_string(),
                ep_fabric: Fabric::Nvlink,
                max_model_len: 131_072,
                max_batch_tokens: 8192,
                cudagraph_capture_sizes: vec![],
                draft_tokens: 8,
                fused_ag_min_rows: DEFAULT_FUSED_AG_MIN_ROWS,
                fused_rs_min_rows: DEFAULT_FUSED_RS_MIN_ROWS,
                sequence_parallel: true,
                nccl_allreduce_time_scale: 1.0,
                prefill_attn_time_scale: 1.0,
                backends: ErgoBackends::default(),
            };
            let model = build(
                format!("ergo_tp{tp_size}_dp{dp_size}"),
                &m,
                &d,
                parallel,
                &demand,
                &bridge,
            )
            .unwrap();
            assert_eq!(model.gpus_per_replica(), 8);
            assert_eq!(model.num_attn_dp_groups(), dp_size);
            assert_eq!(model.num_attn_shards(), tp_size);

            let manifest = model.cost_log_manifest();
            let names: Vec<&str> = manifest.slots.iter().map(|l| l.name.as_str()).collect();
            if tp_size == 1 {
                // TP=1 must omit ALL TP/SP communication leaves.
                for forbidden in [
                    "embed_rs",
                    "wqkv_ag",
                    "wqkv_fused_ag",
                    "wo_rs",
                    "wo_fused_rs",
                    "up_ag",
                    "down_rs",
                    "aux_gather",
                    "final_ag",
                    "batch_sharded_all_to_all",
                    "batch_sharded_gather",
                    "attn_ar",
                    "mlp_ar",
                ] {
                    assert!(
                        !names.iter().any(|n| n.contains(forbidden)),
                        "TP=1 must not contain TP comm leaf {forbidden}"
                    );
                }
            } else {
                assert!(names.iter().any(|n| n.contains("wqkv_fused_ag")));
                assert!(names.iter().any(|n| n.contains("wo_fused_rs")));
            }
            assert!(names.iter().any(|n| n.contains("mega_moe")));

            // Evaluate a skewed multi-DP batch where group 0 has 1024 tokens and others have 512.
            let mut groups = Vec::with_capacity(usize::from(dp_size));
            let mut tokens_per_source_rank = Vec::with_capacity(usize::from(dp_size));
            for g_idx in 0..dp_size {
                let t = if g_idx == 0 { 1024u32 } else { 512u32 };
                groups.push(SpeculativeArchGroupInput {
                    batch_tokens: t,
                    prefill_tokens: t,
                    decode_tokens: 0,
                    prefill_chunk_pairs: vec![(0, t)],
                    decode_requests: vec![],
                    total_kv_len: 0,
                });
                tokens_per_source_rank.push(t);
            }
            let batch = SpeculativeArchInput {
                groups,
                tokens_per_source_rank,
                draft_tokens: 8,
            };
            let mut slots = Vec::new();
            let mut scratch = Vec::new();
            let mut inputs = Vec::new();
            model.eval_speculative_iter_with_inputs(&batch, &mut slots, &mut scratch, &mut inputs);
            assert_eq!(slots.len(), manifest.slots.len());
            assert_eq!(inputs.len(), manifest.slots.len());
        }
    }

    #[test]
    fn nospec_ergo_builds_and_evals_as_iterwise_unified_model() {
        use crate::arch::contract::{ArchGroupInput, UnifiedArchInput};

        let m = load_target();
        let routing = RoutingDistribution::uniform(m.num_experts);
        let demand = ExpertDemand::popularity(&routing, m.num_moe_layers());
        let bridge = PerfApiBridge::structure_only();

        for &(tp_size, dp_size) in &[(8u16, 1u16), (4, 2), (1, 8)] {
            let parallel = ErgoParallel {
                tp_size,
                dp_size,
                gpu_name: "NVIDIA B200".to_string(),
                ep_fabric: Fabric::Nvlink,
                max_model_len: 131_072,
                max_batch_tokens: 8192,
                cudagraph_capture_sizes: vec![],
                draft_tokens: 0,
                fused_ag_min_rows: DEFAULT_FUSED_AG_MIN_ROWS,
                fused_rs_min_rows: DEFAULT_FUSED_RS_MIN_ROWS,
                sequence_parallel: true,
                nccl_allreduce_time_scale: 1.0,
                prefill_attn_time_scale: 1.0,
                backends: ErgoBackends::default(),
            };
            let model = build_nospec(
                format!("ergo_nospec_tp{tp_size}_dp{dp_size}"),
                &m,
                parallel,
                &demand,
                &bridge,
            )
            .unwrap();
            assert_eq!(model.gpus_per_replica(), 8);
            assert_eq!(model.num_attn_dp_groups(), dp_size);
            assert_eq!(model.num_attn_shards(), tp_size);
            assert_eq!(model.kv_cache_layout().parts.len(), 2);

            let manifest = model.cost_log_manifest();
            let names: Vec<&str> = manifest.slots.iter().map(|l| l.name.as_str()).collect();
            assert!(!names.iter().any(|n| n.contains(".draft.")));
            assert!(!names.iter().any(|n| n.contains("aux_gather")));

            let groups = (0..dp_size)
                .map(|_| ArchGroupInput {
                    batch_tokens: 514,
                    prefill_tokens: 512,
                    decode_tokens: 2,
                    prefill_chunk_pairs: vec![(0, 512)],
                    decode_kv_lens: vec![4096, 8192],
                    total_kv_len: 4096 + 8192,
                })
                .collect();
            let batch = UnifiedArchInput {
                groups,
                tokens_per_source_rank: vec![514; usize::from(dp_size)],
                back_pass: None,
            };
            let mut slots = Vec::new();
            let mut scratch = Vec::new();
            let mut inputs = Vec::new();
            model.eval_iter_with_inputs(&batch, &mut slots, &mut scratch, &mut inputs);
            assert_eq!(slots.len(), manifest.slots.len());
            assert_eq!(inputs.len(), manifest.slots.len());
        }
    }

    #[test]
    fn balanced_decode_splits_skewed_global_batches_only() {
        // Uniform batch: no row > 2 * mean -> all stay in main.
        let (main, t0, t1) = split_balanced_decode(&[4096; 16]);
        assert_eq!(main.len(), 16);
        assert!(t0.is_empty());
        assert!(t1.is_empty());

        // Skewed batch: 4 very long requests among 16 short ones.
        let mut skewed = vec![512u32; 16];
        skewed[2] = 65536;
        skewed[5] = 40000;
        skewed[9] = 35000;
        skewed[12] = 30000;
        let (main, t0, t1) = split_balanced_decode(&skewed);
        assert_eq!(t0, vec![65536]);
        assert_eq!(t1, vec![40000, 35000, 30000]);
        assert_eq!(main.len(), 12);
    }

    #[test]
    fn cost_tree_manifest_and_threshold_transitions_512_1024_2048_8192() {
        let model = build_structure_model();
        let manifest = model.cost_log_manifest();
        println!("=== ERGO COST TREE LEAVES ({}) ===", manifest.slots.len());
        for (i, s) in manifest.slots.iter().enumerate() {
            println!("  [{i:02}] {} ({})", s.name, s.kind);
        }
        let names: Vec<&str> = manifest.slots.iter().map(|l| l.name.as_str()).collect();
        assert!(names
            .iter()
            .any(|n| n.contains("layer_0.attn.wqkv_fused_ag")));
        assert!(names
            .iter()
            .any(|n| n.contains("layer_0.dense_mlp.up_proj")));
        assert!(names
            .iter()
            .any(|n| n.contains("swa_moe_layers.mega_moe.mega_moe")));
        assert!(names
            .iter()
            .any(|n| n.contains("global_moe_layers.attn.attn_decode_tier0")));
        assert!(names
            .iter()
            .any(|n| n.contains("global_moe_layers.attn.prefill_kv_dequant")));
        assert!(names
            .iter()
            .any(|n| n.contains("epilogue.batch_sharded_all_to_all")));
        assert!(names.iter().any(|n| n.contains("draft.markov.markov_w2")));

        // Verify threshold transitions across T = 512, 1024, 2048, 8192 via SlotInput.
        let idx = |needle: &str| {
            manifest
                .slots
                .iter()
                .position(|l| l.name == needle)
                .unwrap_or_else(|| panic!("missing leaf {needle}"))
        };
        let i_ag = idx("ergo.swa_moe_layers.attn.wqkv_ag");
        let i_fused_ag = idx("ergo.swa_moe_layers.attn.wqkv_fused_ag");
        let i_wo_rs = idx("ergo.swa_moe_layers.attn.wo_rs");
        let i_fused_rs = idx("ergo.swa_moe_layers.attn.wo_fused_rs");

        let run_prefill = |t: u32| {
            let batch = SpeculativeArchInput {
                groups: vec![SpeculativeArchGroupInput {
                    batch_tokens: t,
                    prefill_tokens: t,
                    decode_tokens: 0,
                    prefill_chunk_pairs: vec![(0, t)],
                    decode_requests: vec![],
                    total_kv_len: 0,
                }],
                tokens_per_source_rank: vec![t],
                draft_tokens: 8,
            };
            let mut slots = Vec::new();
            let mut scratch = Vec::new();
            let mut inputs = Vec::new();
            model.eval_speculative_iter_with_inputs(&batch, &mut slots, &mut scratch, &mut inputs);
            (slots, inputs)
        };

        // Verify threshold transitions across T = 512, 1024, 2048, 8192:
        //   T =  512: unfused wqkv AG + unfused wo RS
        //   T = 1024: unfused wqkv AG + FUSED wo cute_gemm_rs
        //   T = 2048: FUSED wqkv fused_ag_gemm + FUSED wo cute_gemm_rs
        //   T = 8192: FUSED wqkv fused_ag_gemm + FUSED wo cute_gemm_rs
        let check_m = |inp: &SlotInput| -> u32 {
            match inp {
                SlotInput::Gemm(x) => x.m,
                SlotInput::FusedAgGemm(x) => x.m,
                SlotInput::CuteGemmRs(x) => x.m,
                SlotInput::MoeEpCollective(x) => x.per_rank_tokens.iter().copied().sum(),
                _ => panic!("unexpected SlotInput variant"),
            }
        };
        let (_, in512) = run_prefill(512);
        assert_eq!(check_m(&in512[i_ag]), 512);
        assert_eq!(check_m(&in512[i_fused_ag]), 0);
        assert_eq!(check_m(&in512[i_wo_rs]), 512);
        assert_eq!(check_m(&in512[i_fused_rs]), 0);

        let (_, in1024) = run_prefill(1024);
        assert_eq!(check_m(&in1024[i_ag]), 1024);
        assert_eq!(check_m(&in1024[i_fused_ag]), 0);
        assert_eq!(check_m(&in1024[i_wo_rs]), 0);
        assert_eq!(check_m(&in1024[i_fused_rs]), 1024);

        for t in [2048u32, 8192u32] {
            let (slots, inp) = run_prefill(t);
            assert_eq!(slots.len(), manifest.slots.len());
            assert_eq!(check_m(&inp[i_ag]), 0, "T={t} must use fused_ag_gemm");
            assert_eq!(check_m(&inp[i_fused_ag]), t, "T={t} must use fused_ag_gemm");
            assert_eq!(check_m(&inp[i_wo_rs]), 0, "T={t} must use cute_gemm_rs");
            assert_eq!(check_m(&inp[i_fused_rs]), t, "T={t} must use cute_gemm_rs");
        }

        // Skewed decode batch exercises global balanced-decode tier0 + tier1.
        let i_tier0 = idx("ergo.global_moe_layers.attn.attn_decode_tier0");
        let i_tier1 = idx("ergo.global_moe_layers.attn.attn_decode_tier1");
        let mut reqs: Vec<SpeculativeDecodeInput> = (0..12)
            .map(|_| SpeculativeDecodeInput {
                kv_len: 512,
                query_len: 9,
                committed_rows: 1,
            })
            .collect();
        reqs.push(SpeculativeDecodeInput {
            kv_len: 65536,
            query_len: 9,
            committed_rows: 1,
        });
        reqs.push(SpeculativeDecodeInput {
            kv_len: 40000,
            query_len: 9,
            committed_rows: 1,
        });
        let decode_tokens = (reqs.len() as u32) * 9;
        let batch = SpeculativeArchInput {
            groups: vec![SpeculativeArchGroupInput {
                batch_tokens: decode_tokens,
                prefill_tokens: 0,
                decode_tokens,
                prefill_chunk_pairs: vec![],
                decode_requests: reqs,
                total_kv_len: 12 * 512 + 65536 + 40000,
            }],
            tokens_per_source_rank: vec![decode_tokens],
            draft_tokens: 8,
        };
        let mut slots = Vec::new();
        let mut scratch = Vec::new();
        let mut inputs = Vec::new();
        model.eval_speculative_iter_with_inputs(&batch, &mut slots, &mut scratch, &mut inputs);
        assert_eq!(slots.len(), manifest.slots.len());
        match &inputs[i_tier0] {
            SlotInput::PagedAttnBatchDecode(inp) => {
                assert_eq!(inp.batch_size, 1);
                assert_eq!(inp.max_kv_len, 65536);
            }
            _ => panic!("expected PagedAttnBatchDecode for tier0"),
        }
        match &inputs[i_tier1] {
            SlotInput::PagedAttnBatchDecode(inp) => {
                assert_eq!(inp.batch_size, 1);
                assert_eq!(inp.max_kv_len, 40000);
            }
            _ => panic!("expected PagedAttnBatchDecode for tier1"),
        }
    }

    #[test]
    fn short_append_routes_to_decode_not_prefill() {
        let m = load_target();
        let d = load_draft();
        let routing = RoutingDistribution::uniform(m.num_experts);
        let demand = ExpertDemand::popularity(&routing, m.num_moe_layers());
        let bridge = PerfApiBridge::structure_only();

        // 1. DSpark (k=8) model: (prefix=100_000, append=1) joins attn_decode with
        //    max_kv_len=100_001 and leaves attn_prefill & prefill_kv_dequant empty;
        //    (prefix=0, append=1) stays in attn_prefill.
        let parallel = ErgoParallel {
            tp_size: 8,
            dp_size: 1,
            gpu_name: "NVIDIA B200".to_string(),
            ep_fabric: Fabric::Nvlink,
            max_model_len: 131_072,
            max_batch_tokens: 8192,
            cudagraph_capture_sizes: vec![],
            draft_tokens: 8,
            fused_ag_min_rows: DEFAULT_FUSED_AG_MIN_ROWS,
            fused_rs_min_rows: DEFAULT_FUSED_RS_MIN_ROWS,
            sequence_parallel: true,
            nccl_allreduce_time_scale: 1.0,
            prefill_attn_time_scale: 1.0,
            backends: ErgoBackends::default(),
        };
        let model = build(
            "ergo_short_spec".to_string(),
            &m,
            &d,
            parallel.clone(),
            &demand,
            &bridge,
        )
        .unwrap();
        let manifest = model.cost_log_manifest();
        let idx_of = |needle: &str| {
            manifest
                .slots
                .iter()
                .position(|s| s.name.ends_with(needle))
                .unwrap_or_else(|| panic!("missing slot ending with {needle}"))
        };
        let i_dec = idx_of("global_moe_layers.attn.attn_decode");
        let i_pre = idx_of("global_moe_layers.attn.attn_prefill");
        let i_dq = idx_of("global_moe_layers.attn.prefill_kv_dequant");

        let mut slots = Vec::new();
        let mut scratch = Vec::new();
        let mut inputs = Vec::new();

        // Case A: (100_000, 1) -> decode, prefill empty
        let batch_hit = SpeculativeArchInput {
            groups: vec![SpeculativeArchGroupInput {
                batch_tokens: 1,
                prefill_tokens: 1,
                decode_tokens: 0,
                prefill_chunk_pairs: vec![(100_000, 1)],
                decode_requests: vec![],
                total_kv_len: 100_001,
            }],
            tokens_per_source_rank: vec![1],
            draft_tokens: 8,
        };
        model.eval_speculative_iter_with_inputs(&batch_hit, &mut slots, &mut scratch, &mut inputs);
        match &inputs[i_dec] {
            SlotInput::PagedAttnBatchDecode(inp) => {
                assert_eq!(inp.batch_size, 1);
                assert_eq!(inp.max_kv_len, 100_001);
            }
            _ => panic!("expected decode for (100_000, 1)"),
        }
        match &inputs[i_pre] {
            SlotInput::PagedAttnBatchPrefill(inp) => assert!(inp.requests.is_empty()),
            _ => panic!("expected empty prefill for (100_000, 1)"),
        }
        assert_eq!(slots[i_pre].m.time_ms, 0.0);
        match &inputs[i_dq] {
            SlotInput::Elementwise(inp) => assert_eq!(inp.num_tokens, 0),
            _ => panic!("expected 0-token prefill_kv_dequant"),
        }

        // Case B: (0, 1) -> stays in prefill, decode empty
        let batch_prompt1 = SpeculativeArchInput {
            groups: vec![SpeculativeArchGroupInput {
                batch_tokens: 1,
                prefill_tokens: 1,
                decode_tokens: 0,
                prefill_chunk_pairs: vec![(0, 1)],
                decode_requests: vec![],
                total_kv_len: 1,
            }],
            tokens_per_source_rank: vec![1],
            draft_tokens: 8,
        };
        model.eval_speculative_iter_with_inputs(
            &batch_prompt1,
            &mut slots,
            &mut scratch,
            &mut inputs,
        );
        match &inputs[i_pre] {
            SlotInput::PagedAttnBatchPrefill(inp) => assert_eq!(inp.requests, vec![(0, 1)]),
            _ => panic!("expected prefill [(0, 1)]"),
        }
        match &inputs[i_dec] {
            SlotInput::PagedAttnBatchDecode(inp) => assert_eq!(inp.batch_size, 0),
            _ => panic!("expected 0 decode for (0, 1)"),
        }

        // 2. Non-speculative (k=0) model: same routing for (100_000, 1) vs (0, 1).
        let nospec = build_nospec(
            "ergo_short_nospec".to_string(),
            &m,
            ErgoParallel {
                draft_tokens: 0,
                ..parallel
            },
            &demand,
            &bridge,
        )
        .unwrap();
        let ns_manifest = nospec.cost_log_manifest();
        let ns_dec = ns_manifest
            .slots
            .iter()
            .position(|s| s.name.ends_with("global_moe_layers.attn.attn_decode"))
            .unwrap();
        let ns_pre = ns_manifest
            .slots
            .iter()
            .position(|s| s.name.ends_with("global_moe_layers.attn.attn_prefill"))
            .unwrap();

        let ns_hit = UnifiedArchInput {
            groups: vec![crate::arch::ArchGroupInput {
                batch_tokens: 1,
                prefill_tokens: 1,
                decode_tokens: 0,
                prefill_chunk_pairs: vec![(100_000, 1)],
                decode_kv_lens: vec![],
                total_kv_len: 100_001,
            }],
            tokens_per_source_rank: vec![1],
            back_pass: None,
        };
        nospec.eval_iter_with_inputs(&ns_hit, &mut slots, &mut scratch, &mut inputs);
        match &inputs[ns_dec] {
            SlotInput::PagedAttnBatchDecode(inp) => {
                assert_eq!(inp.batch_size, 1);
                assert_eq!(inp.max_kv_len, 100_001);
            }
            _ => panic!("nospec: expected decode for (100_000, 1)"),
        }
        match &inputs[ns_pre] {
            SlotInput::PagedAttnBatchPrefill(inp) => assert!(inp.requests.is_empty()),
            _ => panic!("nospec: expected empty prefill for (100_000, 1)"),
        }
        assert_eq!(slots[ns_pre].m.time_ms, 0.0);
    }

    // ---- replicated residual (SGLang TP + all-reduce EP) ---------------------

    fn parallel_with(tp_size: u16, dp_size: u16, sequence_parallel: bool) -> ErgoParallel {
        ErgoParallel {
            tp_size,
            dp_size,
            gpu_name: "NVIDIA B200".to_string(),
            ep_fabric: Fabric::Nvlink,
            max_model_len: 131_072,
            max_batch_tokens: 8192,
            cudagraph_capture_sizes: vec![],
            draft_tokens: 8,
            fused_ag_min_rows: DEFAULT_FUSED_AG_MIN_ROWS,
            fused_rs_min_rows: DEFAULT_FUSED_RS_MIN_ROWS,
            sequence_parallel,
            nccl_allreduce_time_scale: 1.0,
            prefill_attn_time_scale: 1.0,
            backends: ErgoBackends::default(),
        }
    }

    fn build_with(parallel: ErgoParallel) -> std::result::Result<ErgoModel, BuildError> {
        let m = load_target();
        let d = load_draft();
        let routing = RoutingDistribution::uniform(m.num_experts);
        let demand = ExpertDemand::popularity(&routing, m.num_moe_layers());
        let bridge = PerfApiBridge::structure_only();
        build("ergo".to_string(), &m, &d, parallel, &demand, &bridge)
    }

    fn eval_inputs(model: &ErgoModel, batch: &SpeculativeArchInput) -> Vec<SlotInput> {
        let mut slots = Vec::new();
        let mut scratch = Vec::new();
        let mut inputs = Vec::new();
        model.eval_speculative_iter_with_inputs(batch, &mut slots, &mut scratch, &mut inputs);
        assert_eq!(inputs.len(), model.cost_log_manifest().slots.len());
        inputs
    }

    fn prefill_batch(t: u32) -> SpeculativeArchInput {
        SpeculativeArchInput {
            groups: vec![SpeculativeArchGroupInput {
                batch_tokens: t,
                prefill_tokens: t,
                decode_tokens: 0,
                prefill_chunk_pairs: vec![(0, t)],
                decode_requests: vec![],
                total_kv_len: t,
            }],
            tokens_per_source_rank: vec![t],
            draft_tokens: 8,
        }
    }

    fn verify_batch(requests: u32) -> SpeculativeArchInput {
        let reqs: Vec<SpeculativeDecodeInput> = (0..requests)
            .map(|_| SpeculativeDecodeInput {
                kv_len: 4096,
                query_len: 9,
                committed_rows: 1,
            })
            .collect();
        let rows = requests * 9;
        SpeculativeArchInput {
            groups: vec![SpeculativeArchGroupInput {
                batch_tokens: rows,
                prefill_tokens: 0,
                decode_tokens: rows,
                prefill_chunk_pairs: vec![],
                decode_requests: reqs,
                total_kv_len: requests * 4096,
            }],
            tokens_per_source_rank: vec![rows],
            draft_tokens: 8,
        }
    }

    fn slot(model: &ErgoModel, name: &str) -> usize {
        let manifest = model.cost_log_manifest();
        manifest
            .slots
            .iter()
            .position(|s| s.name == name)
            .unwrap_or_else(|| {
                let names: Vec<&str> = manifest.slots.iter().map(|s| s.name.as_str()).collect();
                panic!("missing leaf {name}; leaves: {names:#?}")
            })
    }

    fn fusion_rows(input: &SlotInput) -> u32 {
        match input {
            SlotInput::AllReduceFusion(x) => x.num_tokens,
            _ => panic!("expected an AllReduceFusion input"),
        }
    }

    #[test]
    fn replicated_residual_swaps_sp_collectives_for_tp_all_reduces() {
        let replicated = build_with(parallel_with(8, 1, false)).unwrap();
        let manifest = replicated.cost_log_manifest();
        // The draft keeps vLLM's pricing; only the target's leaves change.
        let target: Vec<&str> = manifest
            .slots
            .iter()
            .map(|s| s.name.as_str())
            .filter(|n| !n.contains(".draft."))
            .collect();
        for forbidden in [
            "embed_rs",
            "wqkv_ag",
            "wqkv_fused_ag",
            "wo_rs",
            "wo_fused_rs",
            "up_ag",
            "down_rs",
            "aux_gather",
            "final_ag",
        ] {
            assert!(
                !target.iter().any(|n| n.contains(forbidden)),
                "a replicated residual has no SP collective {forbidden}"
            );
        }
        for needed in [
            "ergo.prologue.embed_ar_oneshot",
            "ergo.layer_0.attn.wo_ar_twoshot",
            "ergo.layer_0.dense_mlp.down_ar_nccl",
            "ergo.swa_moe_layers.moe.shared_or_packed_ar_oneshot",
            "ergo.swa_moe_layers.moe.routed_ar_nccl",
            "ergo.global_moe_layers.attn.wo_ar_twoshot",
            "ergo.global_moe_layers.moe.shared_out_norm",
        ] {
            slot(&replicated, needed);
        }

        // The default (sequence-parallel) model is unchanged: no TP all-reduce leaves.
        let sp = build_with(parallel_with(8, 1, true)).unwrap();
        assert!(!sp
            .cost_log_manifest()
            .slots
            .iter()
            .any(|s| s.name.contains("_ar_oneshot") || s.name.contains("shared_out_norm")));
    }

    #[test]
    fn replicated_residual_requires_one_dp_group() {
        match build_with(parallel_with(4, 2, false)) {
            Ok(_) => panic!("replicated residual with dp_size 2 must be refused"),
            Err(error) => assert!(
                format!("{error:?}").contains("dp_size must be 1"),
                "{error:?}"
            ),
        }
        assert!(build_with(parallel_with(4, 2, true)).is_ok());
    }

    #[test]
    fn replicated_moe_all_reduces_split_on_extend_and_pack_on_verify() {
        let model = build_with(parallel_with(8, 1, false)).unwrap();
        let packed = slot(
            &model,
            "ergo.swa_moe_layers.moe.shared_or_packed_ar_twoshot",
        );
        let routed = slot(&model, "ergo.swa_moe_layers.moe.routed_ar_twoshot");
        let attn_ar = slot(&model, "ergo.swa_moe_layers.attn.wo_ar_twoshot");

        // Extend: shared and routed each reduce all T rows, separately.
        let inputs = eval_inputs(&model, &prefill_batch(256));
        assert_eq!(fusion_rows(&inputs[packed]), 256);
        assert_eq!(fusion_rows(&inputs[routed]), 256);
        assert_eq!(fusion_rows(&inputs[attn_ar]), 256);

        // Verify: one packed 2T-row all-reduce, nothing on the routed leaf.
        let inputs = eval_inputs(&model, &verify_batch(4));
        assert_eq!(fusion_rows(&inputs[packed]), 2 * 36);
        assert_eq!(fusion_rows(&inputs[routed]), 0);
        assert_eq!(fusion_rows(&inputs[attn_ar]), 36);
    }

    #[test]
    fn replicated_residual_runs_norms_on_all_rows_and_experts_on_the_ep_shard() {
        let replicated = build_with(parallel_with(8, 1, false)).unwrap();
        let sp = build_with(parallel_with(8, 1, true)).unwrap();
        let batch = prefill_batch(1024);
        let rep_in = eval_inputs(&replicated, &batch);
        let sp_in = eval_inputs(&sp, &batch);

        let norm_rows = |model: &ErgoModel, inputs: &[SlotInput]| match &inputs
            [slot(model, "ergo.prologue.l0_in_norm")]
        {
            SlotInput::RmsNorm(x) => x.m,
            _ => panic!("expected an RmsNorm input"),
        };
        let expert_rows = |model: &ErgoModel, inputs: &[SlotInput]| match &inputs
            [slot(model, "ergo.swa_moe_layers.mega_moe.mega_moe")]
        {
            SlotInput::MegaMoeRelu2Postnorm(x) => x.num_tokens,
            _ => panic!("expected a MegaMoeRelu2Postnorm input"),
        };

        // Sequence parallel: the residual is a cdiv(T, tp) shard.
        assert_eq!(norm_rows(&sp, &sp_in), 1024 / 8);
        // Replicated: every rank holds all T rows...
        assert_eq!(norm_rows(&replicated, &rep_in), 1024);
        // ...but runs the same expert work as EP dispatch of the shard.
        assert_eq!(expert_rows(&replicated, &rep_in), expert_rows(&sp, &sp_in));
    }

    #[test]
    fn sglang_all_reduce_routes_by_message_size() {
        let bridge = PerfApiBridge::structure_only();
        let ar = SglangTpAllReduce::build("t", "ar", &parallel_with(8, 1, false), 8192, &bridge)
            .unwrap();
        // 8 MiB of BF16 rows at hidden 8192 is 512 rows.
        assert_eq!(ar.custom_max_rows, 512);
        assert_eq!(ar.tier(0), 0);
        assert_eq!(ar.tier(1), 1);
        assert_eq!(ar.tier(SGLANG_ONESHOT_MAX_ROWS), 1);
        assert_eq!(ar.tier(SGLANG_ONESHOT_MAX_ROWS + 1), 2);
        assert_eq!(ar.tier(512), 2);
        assert_eq!(ar.tier(513), 3);
    }
}
