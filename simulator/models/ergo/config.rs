//! The Ergo model config, the deployment parameters and the KV cache layout.

use contract::kv_layout::{
    EngineOverhead, KvCacheLayout, KvCachePart, KvPrecision, ModelRole, PartStorage,
};
use kernel::bridge::DType;
use op::AllReducePath;
use model_shared::cuda_graphs::CudaGraphs;
use model_shared::dspark_draft::DsparkConfig;
use model_shared::logits_exchange::LogitsExchange;
use anyhow::{ensure, Context, Result};
use serde_json::Value;
use std::path::Path;

pub const DEFAULT_FUSED_AG_MIN_ROWS: u32 = 2048;

pub const DEFAULT_FUSED_RS_MIN_ROWS: u32 = 1024;

/// Pool 0 KV block size in tokens (matches live vLLM Pool 0 `256 KiB/block/GPU`
/// page geometry; yields `56.39x` vs live vLLM `56.34x` at 131K context).
pub(crate) const KV_BLOCK_TOKENS: u32 = 32;

/// Pool 0 null-block overhead per GPU (`256 KiB/GPU`, 1 Pool 0 page).
pub(crate) const POOL0_NULL_BLOCK_BYTES_PER_GPU: u64 = 262_144;

pub(crate) fn u_field(obj: &Value, key: &str) -> Result<u32> {
    let v = obj
        .get(key)
        .and_then(Value::as_u64)
        .with_context(|| format!("missing integer field `{key}`"))?;
    u32::try_from(v).with_context(|| format!("field `{key}` = {v} overflows u32"))
}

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
pub struct ErgoBackends {
    pub bf16_gemm: Vec<&'static str>,
    /// The draft layers' GEMMs when `DsparkConfig::layer_dtype` is MXFP8.
    pub mxfp8_gemm: Vec<&'static str>,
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
    /// [`AllReduceKernels::FlashinferThenNccl`]'s two families; every TP all-reduce uses them, the draft's and the target's.
    pub all_reduce_fusion: Vec<&'static str>,
    pub all_reduce: Vec<&'static str>,
}

impl Default for ErgoBackends {
    fn default() -> Self {
        Self {
            bf16_gemm: vec!["torch_linear_vllm"],
            mxfp8_gemm: vec!["deepgemm_mxfp8"],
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
            all_reduce_fusion: vec!["flashinfer_mnnvl"],
            all_reduce: vec!["nccl"],
        }
    }
}

/// What the TP all-reduces run on: the draft's, and the target's when it keeps a replicated residual.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AllReduceKernels {
    /// FlashInfer's kernels up to their message limits, NCCL above.
    #[default]
    FlashinferThenNccl,
    /// SGLang's communicator, which picks its kernel by message size itself.
    SglangCommunicator,
}

/// The target's attention kernel family also determines how it writes and stores KV.
/// The draft has its own attention and cache, independent of this choice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetAttention {
    #[default]
    MixedKv,
    PagedFp8,
}

impl TargetAttention {
    pub(super) fn block_tokens(self) -> u32 {
        match self {
            Self::MixedKv => KV_BLOCK_TOKENS,
            Self::PagedFp8 => 64,
        }
    }

    pub(super) fn kv_dtype(self, global: bool) -> DType {
        match self {
            Self::MixedKv if !global => DType::Bf16,
            _ => DType::Fp8E4m3,
        }
    }
}

/// How many CTAs a `paged_fp8` decode call splits the KV of one (request, KV head) over on global-attention layers. Sliding-window
/// layers always take FlashInfer's count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecodeKvSplits {
    /// FlashInfer's own count, `max(1, SMs / (batch · KV heads))`: SGLang without `SGLANG_TRTLLM_MHA_FULL_ATTN_KV_SPLITS`.
    #[default]
    FlashinferCount,
    /// Raised to 32 where FlashInfer's count is lower, as far as SGLang's workspace allows: SGLang with that variable at 32 and
    /// `SGLANG_TRTLLM_MHA_FULL_ATTN_KV_SPLITS_MIN_BS` at 1.
    #[serde(rename = "raised_to_32")]
    RaisedTo32,
}

/// How each TP rank stores the residual between sublayers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidualLayout {
    #[default]
    SequenceParallel,
    Replicated,
}

/// How the routed experts' output reaches every rank of a replicated residual.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpertExchange {
    /// Each rank runs its own experts, and an all-reduce sums the ranks' outputs.
    #[default]
    AllReduceAfterExperts,
    /// Each rank routes its share of the rows, and one kernel sends them to the experts, computes, and writes the result to every rank.
    /// The shared expert runs outside it, split over the TP ranks.
    InMoeKernel,
}

/// Rows per rank in one launch of [`ExpertExchange::InMoeKernel`]: SGLang's `SGLANG_OPT_ERGO_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK` default.
pub(super) const EXCHANGE_ROWS_PER_LAUNCH: u32 = 1920;

#[derive(Clone, Debug)]
pub struct ErgoParallel {
    pub tp_size: u16,
    pub dp_size: u16,
    pub gpu_name: String,
    pub max_model_len: u32,
    pub max_batch_tokens: u32,
    pub graphs: CudaGraphs,
    pub draft_tokens: u32,
    pub fused_ag_min_rows: u32,
    pub fused_rs_min_rows: u32,
    pub residual: ResidualLayout,
    /// Only a replicated residual has this choice; None is its default.
    pub expert_exchange: Option<ExpertExchange>,
    pub attention: TargetAttention,
    /// Only `paged_fp8` has this choice; None is its default.
    pub decode_kv_splits: Option<DecodeKvSplits>,
    pub all_reduce: AllReduceKernels,
    /// The target's and the draft's.
    pub logits_exchange: LogitsExchange,
    pub backends: ErgoBackends,
}

impl ErgoParallel {
    pub(super) fn all_reduce_path(&self) -> AllReducePath {
        match self.all_reduce {
            AllReduceKernels::FlashinferThenNccl => AllReducePath::FusionThenCommunicator { max_rows: self.max_step_rows() },
            AllReduceKernels::SglangCommunicator => AllReducePath::Communicator,
        }
    }

    /// TP1 has no residual exchange and uses the same program for both layouts.
    pub(super) fn layout(&self) -> ResidualLayout {
        if self.tp_size == 1 {
            ResidualLayout::SequenceParallel
        } else {
            self.residual
        }
    }

    pub fn ep_size(&self) -> u16 {
        self.tp_size * self.dp_size
    }

    pub fn max_step_rows(&self) -> u32 {
        self.graphs.max_rows().max(self.max_batch_tokens)
    }
}

/// Target global KV grows with context. SWA retains a window of tokens per request.
/// The draft keeps its own BF16 pool and does not consume target capacity.
pub fn kv_cache_layout(model: &ErgoModelCfg, draft: Option<&DsparkConfig>, tp_size: u16, attention: TargetAttention) -> KvCacheLayout {
    let tp = u32::from(tp_size);
    let global = attention.kv_dtype(true);
    let swa = attention.kv_dtype(false);
    let kv_elements = 2 * u64::from(model.num_key_value_heads) * u64::from(model.head_dim);
    let global_bytes = u64::from(model.num_global_layers()) * kv_elements * u64::from(global.size_bytes());
    let swa_bytes = u64::from(model.num_swa_layers()) * kv_elements * u64::from(swa.size_bytes());
    let block_tokens = attention.block_tokens();
    let fixed_device_bytes = match attention {
        TargetAttention::MixedKv => POOL0_NULL_BLOCK_BYTES_PER_GPU * u64::from(tp),
        // SGLang MHATokenToKVPool allocates size + page_size slots for each layer.
        // One page of each pool absorbs writes from graph padding.
        TargetAttention::PagedFp8 => (global_bytes + swa_bytes) * u64::from(block_tokens),
    };
    let target = KvCacheLayout::new()
        .with_part(KvCachePart::per_token("target_global", global_bytes, KvPrecision::of(global)).sharded(tp))
        .with_part(KvCachePart::sliding_window("target_swa", model.local_attention_window, swa_bytes, KvPrecision::of(swa)).sharded(tp))
        .with_engine(EngineOverhead { block_tokens: Some(block_tokens), fixed_device_bytes });

    let Some(draft) = draft else { return target };
    let draft_bpt = u64::from(draft.num_hidden_layers)
        * 2
        * u64::from(draft.num_key_value_heads)
        * u64::from(draft.head_dim)
        * 2;
    target.with_part(
        KvCachePart::sliding_window("dspark_draft", draft.sliding_window, draft_bpt, KvPrecision::BF16)
            .held_by(ModelRole::Draft)
            .stored_in(PartStorage::OwnPool)
            .sharded(tp),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use model_testing::test_support::config_file;

    fn load_target() -> ErgoModelCfg {
        ErgoModelCfg::from_json(&config_file("ergo_mxfp4.json")).unwrap()
    }

    fn load_draft() -> DsparkConfig {
        DsparkConfig::from_json(&config_file("ergo_dspark.json")).unwrap()
    }

    /// vLLM gives each TP rank `max(1, kv_heads // tp)` draft KV heads.
    #[test]
    fn draft_kv_heads_replicate_when_tp_exceeds_them() {
        let mut d = load_draft();
        assert_eq!(d.kv_heads_per_rank(8), Some(1));
        assert_eq!(d.kv_heads_per_rank(2), Some(4));
        d.num_key_value_heads = 1;
        assert_eq!(d.kv_heads_per_rank(8), Some(1));
        d.num_key_value_heads = 3;
        assert_eq!(d.kv_heads_per_rank(8), None);
    }

    #[test]
    fn configs_parse_exact_ergo_and_dspark_geometry() {
        let m = load_target();
        assert_eq!(m.num_hidden_layers, 64);
        assert_eq!(m.num_dense_blocks, 1);
        assert_eq!(m.num_global_layers(), 16);
        assert_eq!(m.num_swa_layers(), 48);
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
            (draft_gib - 1.54).abs() < 0.01,
            "expected draft weights ~1.54 GiB/GPU (both Markov matrices whole), got {draft_gib:.2} GiB"
        );
        assert!(
            (total_gib - 88.42).abs() < 0.6,
            "expected total weights ~88.42 GiB/GPU, got {total_gib:.2} GiB"
        );
    }

    #[test]
    fn kv_cache_layout_matches_swa_bf16_and_global_fp8() {
        let m = load_target();
        let d = load_draft();
        let layout = kv_cache_layout(&m, Some(&d), 8, TargetAttention::MixedKv);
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
        let nospec_tp1 = kv_cache_layout(&m, None, 1, TargetAttention::MixedKv);
        assert_eq!(nospec_tp1.parts.len(), 2);
        assert_eq!(nospec_tp1.parts[0].per_gpu_bytes_per_entry(), 4096.0 * 8.0);
        assert_eq!(
            nospec_tp1.parts[1].per_gpu_bytes_per_entry(),
            24_576.0 * 8.0
        );
        assert_eq!(nospec_tp1.engine.block_tokens, Some(32));
        assert_eq!(nospec_tp1.engine.fixed_device_bytes, 262_144);
    }
}
