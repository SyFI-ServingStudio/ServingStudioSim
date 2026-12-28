//! The MiniMax M4 model config, the deployment parameters and the KV cache layout.

use engine::contract::kv_layout::{
    gqa_placement, ElementType, EngineOverhead, KvCacheLayout, KvCachePart, KvPrecision, ModelRole,
    PartStorage,
};
use engine::contract::PrefixRedistribution;
use engine::timing::bridge::DType;
use engine::timing::expert_placement::SlotPlacement;
use engine::model::dspark_draft::{dense_weight_bytes, DsparkConfig};
use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;
use std::path::Path;

/// KV page in tokens: one MSA2 selection block (report §3.1, "KV block size").
pub const KV_BLOCK_TOKENS: u32 = 16;

/// The layout part of the MSA2 shared KV vector, the part HiSparse offloads.
pub const MSA2_KV_PART: &str = "msa2_kv";

pub(crate) fn u_field(obj: &Value, key: &str) -> Result<u32> {
    let v = obj
        .get(key)
        .and_then(Value::as_u64)
        .with_context(|| format!("missing integer field `{key}`"))?;
    u32::try_from(v).with_context(|| format!("field `{key}` = {v} overflows u32"))
}

pub(crate) fn quantization(root: &Value, key: &str) -> Result<String> {
    root.get("quantization_config")
        .and_then(|q| q.get(key))
        .and_then(Value::as_str)
        .map(str::to_string)
        .with_context(|| format!("missing string field `quantization_config.{key}`"))
}

#[derive(Clone, Debug)]
pub struct MinimaxM4ModelCfg {
    pub hidden_size: u32,
    pub num_hidden_layers: u32,
    pub first_k_dense_replace: u32,
    pub intermediate_size: u32,
    pub num_attention_heads: u32,
    pub num_key_value_heads: u32,
    pub head_dim: u32,
    pub qk_rope_head_dim: u32,
    pub v_head_dim: u32,
    pub sparse_block_size: u32,
    pub sparse_topk_blocks: u32,
    pub index_n_heads: u32,
    pub index_head_dim: u32,
    pub index_rope_head_dim: u32,
    pub index_compress_ratio: u32,
    pub n_routed_experts: u32,
    pub num_experts_per_tok: u32,
    pub n_shared_experts: u32,
    pub moe_intermediate_size: u32,
    pub scoring_func: String,
    pub vocab_size: u32,
}

/// The released precision (`quantization_config`), the only one priced:
/// every projection (attention + index Q/K, dense FFN, shared expert) MXFP8,
/// routed experts NVFP4 (W4A4 MegaMoE), index cache NVFP4.
pub(crate) const PROJECTION_DTYPE: DType = DType::Mxfp8E4m3;

/// Bytes of one NVFP4 expert with `params` weights: E2M1 values, one E4M3
/// scale per 16, and its two FP32 global scales.
pub(crate) fn nvfp4_expert_bytes(params: u64) -> u64 {
    params * 9 / 16 + 2 * 4
}

impl MinimaxM4ModelCfg {
    pub fn from_json(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading MiniMax-M4 config {}", path.display()))?;
        let root: Value = serde_json::from_str(&text)
            .with_context(|| format!("parsing MiniMax-M4 config {}", path.display()))?;
        let cfg = Self {
            hidden_size: u_field(&root, "hidden_size")?,
            num_hidden_layers: u_field(&root, "num_hidden_layers")?,
            first_k_dense_replace: u_field(&root, "first_k_dense_replace")?,
            intermediate_size: u_field(&root, "intermediate_size")?,
            num_attention_heads: u_field(&root, "num_attention_heads")?,
            num_key_value_heads: u_field(&root, "num_key_value_heads")?,
            head_dim: u_field(&root, "head_dim")?,
            qk_rope_head_dim: u_field(&root, "qk_rope_head_dim")?,
            v_head_dim: u_field(&root, "v_head_dim")?,
            sparse_block_size: u_field(&root, "sparse_block_size")?,
            sparse_topk_blocks: u_field(&root, "sparse_topk_blocks")?,
            index_n_heads: u_field(&root, "index_n_heads")?,
            index_head_dim: u_field(&root, "index_head_dim")?,
            index_rope_head_dim: u_field(&root, "index_rope_head_dim")?,
            index_compress_ratio: u_field(&root, "index_compress_ratio")?,
            n_routed_experts: u_field(&root, "n_routed_experts")?,
            num_experts_per_tok: u_field(&root, "num_experts_per_tok")?,
            n_shared_experts: u_field(&root, "n_shared_experts")?,
            moe_intermediate_size: u_field(&root, "moe_intermediate_size")?,
            scoring_func: root
                .get("scoring_func")
                .and_then(Value::as_str)
                .context("missing string field `scoring_func`")?
                .to_string(),
            vocab_size: u_field(&root, "vocab_size")?,
        };
        for key in [
            "attention_projections",
            "indexer_projections",
            "dense_ffn",
            "shared_expert",
        ] {
            let format = quantization(&root, key)?;
            ensure!(
                format == "mxfp8",
                "quantization_config.{key}: the arch prices MXFP8 projections, got {format:?}"
            );
        }
        for key in ["routed_experts", "index_cache"] {
            let format = quantization(&root, key)?;
            ensure!(
                format == "nvfp4",
                "quantization_config.{key}: the arch prices NVFP4, got {format:?}"
            );
        }
        ensure!(
            cfg.num_key_value_heads == 1,
            "MSA2 caches one shared KV vector per token (num_key_value_heads 1), got {}",
            cfg.num_key_value_heads
        );
        ensure!(
            cfg.v_head_dim + cfg.qk_rope_head_dim == cfg.head_dim,
            "V is the nope slice of the cached vector: v_head_dim {} + rope {} != head_dim {}",
            cfg.v_head_dim,
            cfg.qk_rope_head_dim,
            cfg.head_dim
        );
        ensure!(
            cfg.first_k_dense_replace >= 1 && cfg.first_k_dense_replace < cfg.num_hidden_layers,
            "first_k_dense_replace {} must leave a dense first layer and MoE layers",
            cfg.first_k_dense_replace
        );
        Ok(cfg)
    }

    pub fn num_dense_layers(&self) -> u32 {
        self.first_k_dense_replace
    }

    pub fn num_moe_layers(&self) -> u32 {
        self.num_hidden_layers - self.first_k_dense_replace
    }

    pub(crate) fn expert_params(&self) -> u64 {
        3 * u64::from(self.moe_intermediate_size) * u64::from(self.hidden_size)
    }

    /// Resident target weight bytes per GPU under attention/dense TP `tp` and
    /// expert EP `ep` with `num_redundant_experts` extra (EPLB) slots over the
    /// group: BF16 embedding and LM head (vocab-parallel over TP), MXFP8
    /// attention, indexer, dense FFN and shared expert ([`dense_weight_bytes`]:
    /// per-32 scales included), NVFP4 routed experts on each rank's
    /// `(E + R) / ep` slots, BF16 router (over the logical experts).
    pub fn per_gpu_weight_bytes(&self, tp: u32, ep: u32, num_redundant_experts: u32) -> u64 {
        let h = u64::from(self.hidden_size);
        let tp64 = u64::from(tp);
        let embed_head = 2 * (u64::from(self.vocab_size) / tp64) * h * 2;
        let heads = u64::from(self.num_attention_heads) / tp64;
        let attn = u64::from(self.num_hidden_layers)
            * dense_weight_bytes(
                PROJECTION_DTYPE,
                (heads * u64::from(self.head_dim)
                    + u64::from(self.head_dim)
                    + heads * u64::from(self.v_head_dim)
                    + (u64::from(self.index_n_heads) + 1) * u64::from(self.index_head_dim))
                    * h,
            );
        let dense = u64::from(self.num_dense_layers())
            * dense_weight_bytes(
                PROJECTION_DTYPE,
                3 * (u64::from(self.intermediate_size) / tp64) * h,
            );
        let local_experts = u64::from((self.n_routed_experts + num_redundant_experts) / ep);
        let moe = u64::from(self.num_moe_layers())
            * (local_experts * nvfp4_expert_bytes(self.expert_params())
                + dense_weight_bytes(
                    PROJECTION_DTYPE,
                    u64::from(self.n_shared_experts) * self.expert_params(),
                )
                + u64::from(self.n_routed_experts) * h * 2);
        embed_head + attn + dense + moe
    }
}

#[cfg(test)]
impl MinimaxM4ModelCfg {
    fn attn_params_per_layer(&self) -> u64 {
        let h = u64::from(self.hidden_size);
        let q = u64::from(self.num_attention_heads) * u64::from(self.head_dim);
        let kv = u64::from(self.head_dim);
        let o = u64::from(self.num_attention_heads) * u64::from(self.v_head_dim);
        let index = (u64::from(self.index_n_heads) + 1) * u64::from(self.index_head_dim);
        (q + kv + o + index) * h
    }

    /// Total parameters (embedding and LM head included).
    pub fn total_params(&self) -> u64 {
        let h = u64::from(self.hidden_size);
        let layers = u64::from(self.num_hidden_layers);
        let dense = u64::from(self.num_dense_layers()) * 3 * u64::from(self.intermediate_size) * h;
        let moe = u64::from(self.num_moe_layers())
            * (u64::from(self.n_routed_experts + self.n_shared_experts) * self.expert_params()
                + u64::from(self.n_routed_experts) * h);
        let embed_head = 2 * u64::from(self.vocab_size) * h;
        layers * self.attn_params_per_layer() + dense + moe + embed_head
    }

    /// Parameters a token activates, embedding and LM head excluded.
    pub fn active_params(&self) -> u64 {
        let h = u64::from(self.hidden_size);
        let layers = u64::from(self.num_hidden_layers);
        let dense = u64::from(self.num_dense_layers()) * 3 * u64::from(self.intermediate_size) * h;
        let moe = u64::from(self.num_moe_layers())
            * (u64::from(self.num_experts_per_tok + self.n_shared_experts) * self.expert_params()
                + u64::from(self.n_routed_experts) * h);
        layers * self.attn_params_per_layer() + dense + moe
    }
}

#[derive(Clone, Debug)]
pub struct MinimaxM4Backends {
    /// MXFP8 projection GEMMs (the activation quantization is taken as fused
    /// into its producer).
    pub mxfp8_gemm: Vec<&'static str>,
    pub bf16_gemm: Vec<&'static str>,
    pub elementwise: Vec<&'static str>,
    pub norm: Vec<&'static str>,
    /// The attention sublayer's residual add + RMSNorm (`residual_rms_norm`:
    /// post_norm, and in_norm where its output stays BF16); best per shape.
    pub attn_residual_norm: Vec<&'static str>,
    /// The attention input norm with the residual add and the MXFP8 cast of
    /// the projection operand fused (`rms_norm_mxfp8`, residual), used where
    /// the norm feeds the rank's own MXFP8 projection (tp 1).
    pub attn_in_norm_mxfp8: Vec<&'static str>,
    /// The MoE layers' post-attention norm as one `rms_norm_mxfp8` launch
    /// that also writes the routed NVFP4 operand (`nvfp4_out`).
    pub post_norm_nvfp4: Vec<&'static str>,
    pub act: Vec<&'static str>,
    pub sp_collective: Vec<&'static str>,
    pub mega_gate: Vec<&'static str>,
    /// NVFP4 W4A4 MegaMoE without the shared expert: SGLang's sgl-deep-gemm
    /// `nvfp4_mega_moe`.
    pub mega_moe_nvfp4: Vec<&'static str>,
    /// The NVFP4 MegaMoE launch with the MXFP8 shared expert fused.
    pub mega_moe_nvfp4_fused_shared: Vec<&'static str>,
    /// Candidate MSA2 decode / verify and prefill kernels, selected per shape.
    pub sparse_attn_decode: Vec<&'static str>,
    pub sparse_attn_prefill: Vec<&'static str>,
    /// MSA2 QK glue (`qk_norm_rope_fp8_kv_write`, shared-vector form) of the
    /// separate prologue.
    pub qk_glue: Vec<&'static str>,
    /// The one-launch prologue (`qk_norm_rope_fp8_kv_write_pooled_index`).
    pub attn_prologue: Vec<&'static str>,
    /// The indexer's own key path (separate prologue only).
    pub indexer_kv: Vec<&'static str>,
    pub indexer_elementwise: Vec<&'static str>,
    /// Decode context parallelism's global top-k merge of the ranks'
    /// candidate blocks.
    pub candidate_topk: Vec<&'static str>,
    pub fused_ag_gemm: Vec<&'static str>,
    pub cute_gemm_rs: Vec<&'static str>,
}

impl Default for MinimaxM4Backends {
    fn default() -> Self {
        Self {
            mxfp8_gemm: vec!["deepgemm_mxfp8"],
            bf16_gemm: vec!["torch_linear_vllm"],
            elementwise: vec!["triton_vllm"],
            norm: vec!["vllm_cuda"],
            attn_residual_norm: vec!["vllm_cuda", "vllm_inductor", "flashinfer"],
            attn_in_norm_mxfp8: vec!["tilelang"],
            post_norm_nvfp4: vec!["tilelang"],
            act: vec!["vllm_cuda"],
            sp_collective: vec!["mnnvl_lamport"],
            mega_gate: vec!["deepgemm_sm100"],
            mega_moe_nvfp4: vec!["sgl_deepgemm_nvfp4"],
            mega_moe_nvfp4_fused_shared: vec!["deepgemm_sm100_upstream_nvfp4_gs"],
            sparse_attn_decode: vec![
                "cute_paged_decode",
                "gluon_paged_tcgen05",
                "msa2_official_q8kv8",
                "split_decode",
                "tilelang",
                "triton",
            ],
            sparse_attn_prefill: vec![
                "fa4_paged_prefill",
                "msa2_official_q8kv8",
                "sm100_paged_umma",
                "tilelang",
                "triton",
            ],
            qk_glue: vec!["triton_shared_kv"],
            attn_prologue: vec!["cuda_one_launch"],
            indexer_kv: vec!["tilelang"],
            indexer_elementwise: vec!["triton"],
            candidate_topk: vec!["deep_select"],
            fused_ag_gemm: vec!["vllm_symm_mem"],
            cute_gemm_rs: vec!["vllm_cutedsl"],
        }
    }
}

/// What runs between the qkv/index projection and the indexer's selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionPrologue {
    /// One launch writes the FP8 q / KV and the pooled NVFP4 index keys.
    Fused,
    /// The q/k glue alone; the indexer compresses and stores its own keys.
    Separate,
}

impl AttentionPrologue {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "fused" => Ok(Self::Fused),
            "separate" => Ok(Self::Separate),
            other => anyhow::bail!("attention_prologue must be fused or separate, got {other:?}"),
        }
    }
}

/// How the block indexer's work is placed on the TP ranks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IndexerSplit {
    /// Every rank runs the whole indexer on every row.
    #[default]
    Replicated,
    /// Each rank scores a 1/tp slice of the query rows; block ids all-gathered.
    Rows,
}

impl IndexerSplit {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "replicated" => Ok(Self::Replicated),
            "rows" => Ok(Self::Rows),
            other => bail!("indexer_split must be replicated or rows, got {other:?}"),
        }
    }
}

/// How the DCP exchanges are priced.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DcpExchange {
    /// In-kernel NVLink peer writes: bytes at the one-shot NVLink all-gather
    /// rate plus `sync_ns` of cross-rank waits per layer.
    Fused { sync_ns: u32 },
    /// Four standalone NCCL collectives.
    Nccl,
    /// Free exchanges (upper bound).
    Off,
}

impl DcpExchange {
    /// `dcp_exchange` (`fused` | `nccl` | `none`) with its
    /// `dcp_exchange_sync_us`: positive for `fused`, 0 otherwise.
    pub fn parse(mode: &str, sync_us: f64) -> Result<Self> {
        Ok(match mode {
            "fused" => {
                ensure!(
                    sync_us.is_finite() && sync_us > 0.0,
                    "fused DCP exchanges need dcp_exchange_sync_us > 0 (the measured per-layer \
                     cross-rank wait), got {sync_us}"
                );
                Self::Fused {
                    sync_ns: (sync_us * 1e3).round() as u32,
                }
            }
            "nccl" | "none" => {
                ensure!(
                    sync_us == 0.0,
                    "dcp_exchange_sync_us applies to fused exchanges only"
                );
                if mode == "nccl" {
                    Self::Nccl
                } else {
                    Self::Off
                }
            }
            other => bail!("dcp_exchange must be fused, nccl or none, got {other:?}"),
        })
    }
}

/// Where a request's attention state lives and which ranks run its attention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionPlacement {
    /// A DP group shards its attention heads over `tp_size` ranks (TP / DP
    /// archs); the KV and index cache are replicated on them.
    HeadParallel,
    /// Every rank owns its requests' KV, index cache, indexer and all-head
    /// attention; only W_q / W_o (and the dense FFN) are TP over the
    /// projection group.
    RequestOwned,
    /// Decode only, one projection group: every request's KV and index keys
    /// sharded by selection block over the `tp` ranks, which score, select
    /// and attend their own blocks and exchange candidates and partial
    /// outputs.
    DecodeContextParallel { exchange: DcpExchange },
    /// Prefill only, one attention group over every rank: each chunk's rows
    /// split into contiguous segments, one per rank, and the KV and index
    /// cache replicated on all of them.
    ContextParallel,
}

impl AttentionPlacement {
    /// The owner tag's `attention_placement`, with the DCP exchange keys
    /// (`dcp_exchange`, `dcp_exchange_sync_us`; checked for `dcp` only).
    pub fn parse(s: &str, dcp_exchange: &str, dcp_exchange_sync_us: f64) -> Result<Self> {
        match s {
            "owner" => Ok(Self::RequestOwned),
            "dcp" => Ok(Self::DecodeContextParallel {
                exchange: DcpExchange::parse(dcp_exchange, dcp_exchange_sync_us)?,
            }),
            other => anyhow::bail!("attention_placement must be owner or dcp, got {other:?}"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct MinimaxM4Parallel {
    pub tp_size: u16,
    pub dp_size: u16,
    pub gpu_name: String,
    pub max_model_len: u32,
    pub max_batch_tokens: u32,
    pub cudagraph_capture_sizes: Vec<u32>,
    /// 0 = target-only decoding; 1..=block_size = DSpark verifying k tokens.
    pub draft_tokens: u32,
    /// Padded rows from which TP sections compare the fused BF16 all-gather +
    /// GEMM / GEMM + reduce-scatter with the MXFP8 GEMM paths.
    pub fused_ag_min_rows: u32,
    pub fused_rs_min_rows: u32,
    pub attention_prologue: AttentionPrologue,
    /// Placement of the block indexer on the TP attention ranks (head-parallel
    /// attention only).
    pub indexer_split: IndexerSplit,
    pub attention: AttentionPlacement,
    /// Every DSpark draft TP all-reduce as an NCCL all-reduce (no fused
    /// all-reduce + norm launch), as the owner deployment's draft runs on a
    /// projection group the fused kernel was not set up for.
    pub draft_nccl_all_reduce: bool,
    /// Where the routed experts sit on the EP group's slots: contiguous (no
    /// redundancy), EPLB over `num_redundant` extra slots, or forced balance.
    pub expert_placement: SlotPlacement,
    pub backends: MinimaxM4Backends,
}

/// The EP group's slot placement from the arch keys `num_redundant_experts`
/// and `force_load_balance` (named as DeepSeek-V4.1's DeepInfer keys): forced
/// balance over all slots when set, else EPLB when there are redundant slots,
/// else the contiguous one-slot-per-expert layout.
pub fn expert_placement(num_redundant_experts: u32, force_load_balance: bool) -> SlotPlacement {
    if force_load_balance {
        SlotPlacement::ForcedBalance {
            num_redundant: num_redundant_experts,
        }
    } else if num_redundant_experts > 0 {
        SlotPlacement::Eplb {
            num_redundant: num_redundant_experts,
        }
    } else {
        SlotPlacement::Contiguous
    }
}

impl MinimaxM4Parallel {
    pub fn ep_size(&self) -> u16 {
        self.tp_size * self.dp_size
    }

    /// Attention DP groups the scheduler fills: one per rank under owner
    /// attention, one over all ranks under context parallelism, else one per
    /// TP group.
    pub fn attn_dp_groups(&self) -> u16 {
        match self.attention {
            AttentionPlacement::HeadParallel | AttentionPlacement::DecodeContextParallel { .. } => {
                self.dp_size
            }
            AttentionPlacement::RequestOwned => self.ep_size(),
            AttentionPlacement::ContextParallel => 1,
        }
    }

    /// Ranks one request's attention state is placed on.
    pub fn attn_shards(&self) -> u16 {
        match self.attention {
            AttentionPlacement::HeadParallel | AttentionPlacement::DecodeContextParallel { .. } => {
                self.tp_size
            }
            AttentionPlacement::RequestOwned => 1,
            AttentionPlacement::ContextParallel => self.ep_size(),
        }
    }

    /// How a prefix stored once between the ranks reaches the ranks that
    /// replicate it. MSA2's one KV head and its index keys are whole on every
    /// TP rank, so a target-only (prefill) TP group gathers its tier reads.
    /// The speculative face lists none: its ranks each keep, and read, a
    /// whole copy.
    pub fn prefix_redistribution(&self) -> PrefixRedistribution {
        match self.attention {
            AttentionPlacement::ContextParallel => PrefixRedistribution::WholePrefix,
            AttentionPlacement::HeadParallel if self.tp_size > 1 && self.draft_tokens == 0 => {
                PrefixRedistribution::TierReads
            }
            AttentionPlacement::HeadParallel
            | AttentionPlacement::DecodeContextParallel { .. }
            | AttentionPlacement::RequestOwned => PrefixRedistribution::None,
        }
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

/// Bytes of one compressed index key (centroid row) in the cache: NVFP4, E2M1
/// codes plus one E4M3 scale per 16 values (MSA nv_dev E2E_DEFINITIONS.md
/// section 1.1 "Index-K compression"; `idx_cache` [blocks, 4, 64] +
/// `idx_cache_scales` [blocks, 4, 8]).
pub fn index_key_bytes(index_head_dim: u32) -> u32 {
    index_head_dim / 2 + index_head_dim.div_ceil(16)
}

/// [`kv_cache_layout`], with the target's KV and index keys sharded over the
/// `tp` shards instead of replicated when `context_sharded` (decode context
/// parallelism: each rank holds `1/tp` of every request's blocks).
pub fn kv_cache_layout_placed(
    model: &MinimaxM4ModelCfg,
    draft: &DsparkConfig,
    tp_size: u16,
    context_sharded: bool,
) -> KvCacheLayout {
    let tp = u32::from(tp_size);
    let target = |part: KvCachePart| {
        if context_sharded {
            part.sharded(tp)
        } else {
            part.replicated(tp)
        }
    };
    let layers = u64::from(model.num_hidden_layers);
    let kv_bpt = layers * u64::from(model.head_dim); // FP8: 1 B/elem
    let index_entry = layers * u64::from(index_key_bytes(model.index_head_dim));
    let draft_bpt = u64::from(draft.num_hidden_layers)
        * 2
        * u64::from(draft.num_key_value_heads)
        * u64::from(draft.head_dim)
        * 2;
    KvCacheLayout::new()
        .with_part(target(KvCachePart::per_token(
            "msa2_kv",
            kv_bpt,
            KvPrecision::FP8_E4M3,
        )))
        .with_part(target(KvCachePart::compressed(
            "msa2_index",
            model.index_compress_ratio,
            index_entry,
            KvPrecision::block_scaled(ElementType::Fp4E2m1, ElementType::Fp8E4m3, 16),
        )))
        .with_part(
            KvCachePart::sliding_window(
                "dspark_draft",
                draft.sliding_window,
                draft_bpt,
                KvPrecision::BF16,
            )
            .held_by(ModelRole::Draft)
            .stored_in(PartStorage::OwnPool)
            .placed(gqa_placement(
                u64::from(draft.num_key_value_heads),
                u64::from(tp),
            )),
        )
        .with_engine(EngineOverhead {
            block_tokens: Some(KV_BLOCK_TOKENS),
            fixed_device_bytes: 0,
        })
}
