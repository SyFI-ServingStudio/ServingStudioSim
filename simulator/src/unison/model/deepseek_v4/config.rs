//! The DeepSeek-V4 checkpoint config, the engine's kernels, what it can deploy, and how it reads an iteration.

use crate::arch_selector::config::ModelSpec;
use crate::contract::kv_layout::{
    ElementType, EngineOverhead, KvCacheLayout, KvCachePart, KvElements, KvPrecision,
};
use crate::contract::UnifiedArchInput;
use crate::timing::kernels::kv_compress_store::FP8_DS_MLA_ROW_BYTES;
use crate::timing::routing::RoutingDistribution;
use crate::timing::{BuildError, Dim};
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use std::path::Path;

pub(crate) const ARCH_KIND: &str = "deepseek_v4_vllm";

pub(crate) const CHECKPOINT_LAYERS: u32 = 43;

pub(crate) const NUM_HASH_LAYERS: u32 = 3;

pub(crate) const HIDDEN: u32 = 4096;

pub(crate) const NUM_EXPERTS: u32 = 256;

pub(crate) const TOP_K: u32 = 6;

pub(crate) const EXPERT_WIDTH: u32 = 2048;

pub(crate) const VOCAB_SIZE: u32 = 129_280;

pub(crate) const MHC_BACKENDS: &[&str] = &["vllm_tilelang"];

pub(crate) const QUANT_BACKENDS: &[&str] = &["vllm_cuda"];

pub(crate) const GEMM_BACKENDS: &[&str] = &["deepgemm"];

pub(crate) const FP32_GEMM_BACKENDS: &[&str] = &["torch_cublas"];

pub(crate) const CLAMPED_SWIGLU_BACKENDS: &[&str] = &["vllm_inductor"];

pub(crate) const COLLECTIVE_BACKENDS: &[&str] = &["vllm_pynccl"];

pub(crate) const MARLIN_BACKENDS: &[&str] = &["vllm_marlin"];

#[derive(Clone, Debug)]
pub struct DeepseekV4ModelCfg {
    pub num_layers: u32,
    pub hidden_size: Dim,
    pub hc_mult: u32,
    pub num_attention_heads: Dim,
    pub num_kv_heads: Dim,
    pub head_dim: Dim,
    pub rope_dim: Dim,
    pub index_num_heads: Dim,
    pub index_head_dim: Dim,
    pub selected_k: u32,
    pub q_lora_rank: Dim,
    pub o_lora_rank: Dim,
    pub o_groups: Dim,
    pub num_experts: Dim,
    pub top_k: u32,
    pub expert_intermediate: Dim,
    pub num_shared_experts: u32,
    pub vocab_size: Dim,
    pub max_model_len: u32,
    pub sliding_window: u32,
    pub compress_ratios: Vec<u32>,
}

#[derive(Deserialize)]
pub(crate) struct JsonDeepseekV4Config {
    architectures: Vec<String>,
    model_type: String,
    torch_dtype: String,
    hidden_size: u32,
    hc_mult: u32,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    qk_rope_head_dim: u32,
    index_n_heads: u32,
    index_head_dim: u32,
    index_topk: u32,
    q_lora_rank: u32,
    o_lora_rank: u32,
    o_groups: u32,
    n_routed_experts: u32,
    num_experts_per_tok: u32,
    moe_intermediate_size: u32,
    n_shared_experts: u32,
    vocab_size: u32,
    num_hash_layers: u32,
    max_position_embeddings: u32,
    sliding_window: u32,
    compress_ratios: Vec<u32>,
    expert_dtype: String,
    scoring_func: String,
    topk_method: String,
    norm_topk_prob: bool,
}

impl DeepseekV4ModelCfg {
    pub fn from_json(path: &Path, spec: &ModelSpec) -> Result<Self> {
        ensure!(spec.fp8, "{ARCH_KIND} requires fp8=true");
        ensure!(
            spec.num_layers.is_none() && spec.sim_num_layers.is_none(),
            "{ARCH_KIND} requires the exact heterogeneous 43-layer schedule"
        );
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading DeepSeek V4 config {}", path.display()))?;
        let raw: JsonDeepseekV4Config = serde_json::from_str(&text).context("parsing JSON")?;
        ensure!(raw.architectures == ["DeepseekV4ForCausalLM"]);
        ensure!(raw.model_type == "deepseek_v4");
        ensure!(raw.torch_dtype == "bfloat16");
        ensure!(raw.expert_dtype == "fp4");
        ensure!(raw.scoring_func == "sqrtsoftplus");
        ensure!(raw.topk_method == "noaux_tc" && raw.norm_topk_prob);
        for (name, actual, expected) in [
            ("hidden_size", raw.hidden_size, HIDDEN),
            ("hc_mult", raw.hc_mult, 4),
            (
                "num_hidden_layers",
                raw.num_hidden_layers,
                CHECKPOINT_LAYERS,
            ),
            ("num_attention_heads", raw.num_attention_heads, 64),
            ("num_key_value_heads", raw.num_key_value_heads, 1),
            ("head_dim", raw.head_dim, 512),
            ("qk_rope_head_dim", raw.qk_rope_head_dim, 64),
            ("index_n_heads", raw.index_n_heads, 64),
            ("index_head_dim", raw.index_head_dim, 128),
            ("index_topk", raw.index_topk, 512),
            ("sliding_window", raw.sliding_window, 128),
            ("q_lora_rank", raw.q_lora_rank, 1024),
            ("o_lora_rank", raw.o_lora_rank, 1024),
            ("o_groups", raw.o_groups, 8),
            ("n_routed_experts", raw.n_routed_experts, NUM_EXPERTS),
            ("num_experts_per_tok", raw.num_experts_per_tok, TOP_K),
            (
                "moe_intermediate_size",
                raw.moe_intermediate_size,
                EXPERT_WIDTH,
            ),
            ("n_shared_experts", raw.n_shared_experts, 1),
            ("vocab_size", raw.vocab_size, VOCAB_SIZE),
            ("num_hash_layers", raw.num_hash_layers, NUM_HASH_LAYERS),
            (
                "max_position_embeddings",
                raw.max_position_embeddings,
                1_048_576,
            ),
        ] {
            ensure!(
                actual == expected,
                "{name} must be {expected}, got {actual}"
            );
        }
        ensure!(
            raw.compress_ratios.len() == CHECKPOINT_LAYERS as usize + 3
                && raw.compress_ratios[CHECKPOINT_LAYERS as usize..] == [0, 0, 0]
        );
        let normalized = raw.compress_ratios[..CHECKPOINT_LAYERS as usize]
            .iter()
            .map(|&ratio| if ratio == 0 { 1 } else { ratio })
            .collect::<Vec<_>>();
        ensure!(normalized[..5] == [1, 1, 4, 128, 4]);
        ensure!(normalized[5..]
            .iter()
            .enumerate()
            .all(|(index, &ratio)| ratio == if index % 2 == 0 { 128 } else { 4 }));
        Ok(Self {
            num_layers: raw.num_hidden_layers,
            hidden_size: raw.hidden_size.into(),
            hc_mult: raw.hc_mult,
            num_attention_heads: raw.num_attention_heads.into(),
            num_kv_heads: raw.num_key_value_heads.into(),
            head_dim: raw.head_dim.into(),
            rope_dim: raw.qk_rope_head_dim.into(),
            index_num_heads: raw.index_n_heads.into(),
            index_head_dim: raw.index_head_dim.into(),
            selected_k: raw.index_topk,
            q_lora_rank: raw.q_lora_rank.into(),
            o_lora_rank: raw.o_lora_rank.into(),
            o_groups: raw.o_groups.into(),
            num_experts: raw.n_routed_experts.into(),
            top_k: raw.num_experts_per_tok,
            expert_intermediate: raw.moe_intermediate_size.into(),
            num_shared_experts: raw.n_shared_experts,
            vocab_size: raw.vocab_size.into(),
            max_model_len: raw.max_position_embeddings,
            sliding_window: raw.sliding_window,
            compress_ratios: normalized,
        })
    }
}

#[derive(Clone, Debug)]
pub struct DeepseekV4VllmParallel {
    pub ep_size: u16,
    pub nvl_num_gpu: u16,
    pub gpu_name: String,
    pub serialize_streams: bool,
    /// vLLM's `--max-num-batched-tokens`: the most tokens one step runs, which
    /// sizes the attention buffers and splits the indexer's prefill launches.
    pub max_num_batched_tokens: u32,
}

pub(crate) fn fit_failed(reason: impl Into<String>) -> BuildError {
    BuildError::FitFailed {
        kind: ARCH_KIND,
        reason: reason.into(),
    }
}

/// Whether the engine runs this deployment.
pub(crate) fn check_deployment(
    parallel: &DeepseekV4VllmParallel,
    routing: &RoutingDistribution,
) -> std::result::Result<(), BuildError> {
    // Every layer runs the PyNCCL EP all-gather/reduce-scatter pair, which
    // needs two or more ranks (PyNcclCommunicator disables itself at one).
    if parallel.ep_size < 2 || !NUM_EXPERTS.is_multiple_of(u32::from(parallel.ep_size)) {
        return Err(fit_failed(format!(
            "ep_size {} must be >= 2 and divide the {NUM_EXPERTS} experts",
            parallel.ep_size
        )));
    }
    // The EP collectives are priced on NVLink only; the graph has no
    // inter-node path.
    if parallel.nvl_num_gpu != parallel.ep_size {
        return Err(fit_failed(format!(
            "nvl_num_gpu {} must equal ep_size {}: the EP group is one NVLink domain",
            parallel.nvl_num_gpu, parallel.ep_size
        )));
    }
    if routing.num_experts() != NUM_EXPERTS {
        return Err(fit_failed("routing distribution must contain 256 experts"));
    }
    Ok(())
}

/// One DP rank's cache (every DP rank keeps a whole copy), in vLLM's packed
/// groups (fork `v1/kv_cache_interface.py`, BLHNC layout).
///
/// Per 256-token block, the full-attention group packs every C4 layer's
/// compressed rows (one 584 B fp8_ds_mla row per 4 tokens) and indexer keys
/// (132 B per 4 tokens), and every C128 layer's rows (one per 128 tokens); each
/// layer's page rounds up to 576 B. That page, 1,002,240 B, is the pool's block,
/// and a block of any other group costs the same. Every layer keeps a 128-token
/// sliding window of 584 B rows in 64-token blocks; C4 layers keep their KV and
/// indexer compressor states for the last 8 tokens in 4-token blocks, C128
/// layers theirs for the last 128 tokens in 8-token blocks. Each windowed kind
/// fills `ceil(pages / block)` groups, so it pays that many blocks per its own
/// block of tokens. vLLM reserves one null block.
pub(crate) fn kv_cache_layout(model: &DeepseekV4ModelCfg) -> KvCacheLayout {
    const BLOCK_TOKENS: u64 = 256;
    const PAGE_ALIGN: u64 = 576;
    const SWA_BLOCK_TOKENS: u64 = 64;
    const FP32: u64 = 4;
    let page = |entries: u64, bytes: u64| (entries * bytes).div_ceil(PAGE_ALIGN) * PAGE_ALIGN;
    let layers_at = |ratio: u32| {
        model
            .compress_ratios
            .iter()
            .filter(|&&r| r == ratio)
            .count() as u64
    };
    let (all, c4, c128) = (
        model.compress_ratios.len() as u64,
        layers_at(4),
        layers_at(128),
    );
    let row = u64::from(FP8_DS_MLA_ROW_BYTES);
    let (head_dim, index_dim) = (
        u64::from(model.head_dim.get()),
        u64::from(model.index_head_dim.get()),
    );
    let index_row = index_dim + FP32; // fp8 key + fp32 scale
    let (c4_entries, c128_entries) = (BLOCK_TOKENS / 4, BLOCK_TOKENS / 128);
    let block =
        c4 * (page(c4_entries, row) + page(c4_entries, index_row)) + c128 * page(c128_entries, row);
    // Bytes per token of a windowed kind whose layers' pages fill whole groups.
    let windowed = |pages: u64, block_tokens: u64| pages.div_ceil(block) * block / block_tokens;

    // Each compressor keeps [kv, score] rows in fp32 for the tokens it has not
    // folded yet: two ratios' worth at C4 (overlapping windows), one at C128.
    let (c4_state_block, c128_state_block) = (4, 8);
    let c4_state = 2 * 2 * (head_dim + index_dim) * FP32;
    let c4_state_pages = c4
        * (page(c4_state_block, 2 * 2 * head_dim * FP32)
            + page(c4_state_block, 2 * 2 * index_dim * FP32));
    let c128_state = 2 * head_dim * FP32;
    // `fp8_ds_mla`: 448 fp8 values with a ue8m0 scale per 64 (seven scales and
    // a pad byte) beside the 64 bf16 rope values.
    let row_precision = || {
        KvPrecision::mixed(&[
            (
                "latent",
                KvElements::block_scaled(ElementType::Fp8E4m3, ElementType::Ue8m0, 64),
            ),
            ("rope", KvElements::plain(ElementType::Bf16)),
        ])
    };
    let index_precision = KvPrecision::block_scaled(
        ElementType::Fp8E4m3,
        ElementType::Fp32,
        model.index_head_dim.get(),
    );
    KvCacheLayout::new()
        .with_part(
            KvCachePart::sliding_window("swa", model.sliding_window, all * row, row_precision())
                .padded_to(windowed(
                    all * page(SWA_BLOCK_TOKENS, row),
                    SWA_BLOCK_TOKENS,
                )),
        )
        .with_part(
            KvCachePart::compressed("c4_kv", 4, c4 * row, row_precision())
                .padded_to(c4 * page(c4_entries, row) / c4_entries),
        )
        .with_part(
            KvCachePart::compressed("c4_indexer", 4, c4 * index_row, index_precision)
                .padded_to(c4 * page(c4_entries, index_row) / c4_entries),
        )
        .with_part(
            KvCachePart::compressed("c128_kv", 128, c128 * row, row_precision())
                .padded_to(c128 * page(c128_entries, row) / c128_entries),
        )
        .with_part(
            KvCachePart::sliding_window(
                "c4_compressor_state",
                2 * 4,
                c4 * c4_state,
                KvPrecision::FP32,
            )
            .padded_to(windowed(c4_state_pages, c4_state_block)),
        )
        .with_part(
            KvCachePart::sliding_window(
                "c128_compressor_state",
                128,
                c128 * c128_state,
                KvPrecision::FP32,
            )
            .padded_to(windowed(
                c128 * page(c128_state_block, c128_state),
                c128_state_block,
            )),
        )
        .with_engine(EngineOverhead {
            block_tokens: Some(BLOCK_TOKENS as u32),
            fixed_device_bytes: block,
        })
}

pub(crate) fn critical_contiguous_shard(ppm: &[u32], partitions: usize) -> Vec<u32> {
    assert_eq!(ppm.len() % partitions, 0);
    ppm.chunks_exact(ppm.len() / partitions)
        .max_by_key(|shard| shard.iter().map(|&mass| u64::from(mass)).sum::<u64>())
        .unwrap()
        .to_vec()
}

pub(crate) struct NormalizedInput {
    pub(crate) attention: DeepseekV4AttentionLocalWorkletInput,
    pub(crate) per_rank_tokens: Vec<u32>,
    pub(crate) local_tokens: u32,
    pub(crate) gathered_tokens: u32,
    pub(crate) logits_tokens: u32,
}

pub(crate) fn normalize_input(
    input: &UnifiedArchInput,
    ep_size: u16,
) -> std::result::Result<NormalizedInput, String> {
    if input.groups.len() != usize::from(ep_size)
        || input.tokens_per_source_rank.len() != usize::from(ep_size)
    {
        return Err(format!(
            "DeepSeek V4 requires exactly {ep_size} DP/EP rank inputs"
        ));
    }
    for (rank, group) in input.groups.iter().enumerate() {
        let append_sum = group
            .prefill_chunk_pairs
            .iter()
            .try_fold(0_u32, |sum, &(_, append)| {
                sum.checked_add(append).ok_or("prefill token sum overflow")
            })?;
        if append_sum != group.prefill_tokens
            || group.decode_tokens != group.decode_kv_lens.len() as u32
            || group.batch_tokens
                != group
                    .prefill_tokens
                    .checked_add(group.decode_tokens)
                    .ok_or("batch token sum overflow")?
            || input.tokens_per_source_rank[rank] != group.batch_tokens
        {
            return Err(format!("rank {rank} token accounting is inconsistent"));
        }
    }
    let critical_rank = input
        .groups
        .iter()
        .enumerate()
        .max_by_key(|(_, group)| group.batch_tokens)
        .map(|(rank, _)| rank)
        .unwrap();
    let group = &input.groups[critical_rank];
    let prefill_query_context_pairs = group
        .prefill_chunk_pairs
        .iter()
        .map(|&(prefix, append)| {
            prefix
                .checked_add(append)
                .map(|context| (append, context))
                .ok_or("prefill context overflow")
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let gathered_tokens = input
        .tokens_per_source_rank
        .iter()
        .try_fold(0_u32, |sum, &tokens| {
            sum.checked_add(tokens).ok_or("gathered token sum overflow")
        })?;
    let logits_tokens = input
        .groups
        .iter()
        .map(|group| group.request_count())
        .max()
        .unwrap_or(0);
    Ok(NormalizedInput {
        attention: DeepseekV4AttentionLocalWorkletInput {
            num_tokens: group.batch_tokens,
            num_insert_tokens: group.batch_tokens,
            prefill_query_context_pairs,
            decode_kv_lens: group.decode_kv_lens.clone(),
        },
        per_rank_tokens: input.tokens_per_source_rank.clone(),
        local_tokens: group.batch_tokens,
        gathered_tokens,
        logits_tokens,
    })
}

#[derive(Clone, Debug, Default)]
pub struct DeepseekV4AttentionLocalWorkletInput {
    /// Rows consumed by the common projection spine, including DP padding.
    pub num_tokens: u32,
    /// Actual rows whose KV state is inserted; excludes DP padding.
    pub num_insert_tokens: u32,
    pub prefill_query_context_pairs: Vec<(u32, u32)>,
    /// Resident KV length before each one-token decode row.
    pub decode_kv_lens: Vec<u32>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::ArchGroupInput;

    #[test]
    fn ragged_dp_input_preserves_collective_topology_and_lowers_only_the_busiest_attention_rank() {
        let groups = vec![
            ArchGroupInput {
                batch_tokens: 4,
                prefill_tokens: 4,
                decode_tokens: 0,
                prefill_chunk_pairs: vec![(8, 4)],
                decode_kv_lens: vec![],
                total_kv_len: 0,
            },
            ArchGroupInput {
                batch_tokens: 2,
                prefill_tokens: 0,
                decode_tokens: 2,
                prefill_chunk_pairs: vec![],
                decode_kv_lens: vec![31, 63],
                total_kv_len: 94,
            },
            ArchGroupInput::default(),
            ArchGroupInput {
                batch_tokens: 3,
                prefill_tokens: 3,
                decode_tokens: 0,
                prefill_chunk_pairs: vec![(0, 3)],
                decode_kv_lens: vec![],
                total_kv_len: 0,
            },
        ];
        let normalized = normalize_input(
            &UnifiedArchInput {
                redistributed_prefix_tokens: Vec::new(),
                groups,
                tokens_per_source_rank: vec![4, 2, 0, 3],
                back_pass: None,
            },
            4,
        )
        .unwrap();
        assert_eq!(normalized.per_rank_tokens, [4, 2, 0, 3]);
        assert_eq!(normalized.gathered_tokens, 9);
        assert_eq!(normalized.local_tokens, 4);
        assert_eq!(normalized.attention.prefill_query_context_pairs, [(4, 12)]);
    }

    #[test]
    fn popularity_selects_one_real_contiguous_shard_without_reordering_experts() {
        let mut ppm = vec![1; 256];
        ppm[128] = 100;
        ppm[191] = 50;
        assert_eq!(critical_contiguous_shard(&ppm, 4), ppm[128..192]);
        assert_eq!(critical_contiguous_shard(&ppm, 8), ppm[128..160]);
    }

    fn model_cfg() -> DeepseekV4ModelCfg {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/model/config/deepseek_v4_flash_0731.json"
        );
        let spec = ModelSpec {
            model_config: path.to_string(),
            num_layers: None,
            sim_num_layers: None,
            fp8: true,
            unison: false,
        };
        DeepseekV4ModelCfg::from_json(Path::new(path), &spec).unwrap()
    }

    fn parallel(ep_size: u16, gpu_name: &str) -> DeepseekV4VllmParallel {
        DeepseekV4VllmParallel {
            ep_size,
            nvl_num_gpu: ep_size,
            gpu_name: gpu_name.to_string(),
            serialize_streams: false,
            max_num_batched_tokens: 8192,
        }
    }

    #[test]
    fn kv_cache_layout_reproduces_vllms_packed_groups() {
        use crate::worker::kv::{KvAccounting, KvAccountingOptions};
        let layout = kv_cache_layout(&model_cfg());
        let padded = |name: &str| {
            let part = layout.parts.iter().find(|part| part.name == name).unwrap();
            (
                part.bytes_per_entry,
                part.overhead.padded_bytes_per_entry.unwrap(),
            )
        };
        // The full group's page is the pool's block: 3,915 B per token.
        assert_eq!(layout.engine.fixed_device_bytes, 1_002_240);
        assert_eq!(
            layout.per_token_bytes(),
            (21 * 584 + 21 * 132) / 4 + 20 * 584 / 128
        );
        assert_eq!(padded("c4_kv"), (21 * 584, 21 * 585));
        assert_eq!(padded("c4_indexer"), (21 * 132, 21 * 135));
        assert_eq!(padded("c128_kv"), (20 * 584, 20 * 864));
        // Two SWA groups of 64-token blocks, one C4-state group of 4-token
        // blocks, one C128-state group of 8-token blocks.
        assert_eq!(padded("swa"), (43 * 584, 2 * 1_002_240 / 64));
        assert_eq!(
            padded("c4_compressor_state"),
            (21 * (8192 + 2048), 1_002_240 / 4)
        );
        assert_eq!(padded("c128_compressor_state"), (20 * 4096, 1_002_240 / 8));

        // The fork's "Maximum concurrency for 1,048,576 tokens per request" at
        // 82.36 GiB per rank: 8.19x with async scheduling (two batches of 8192
        // tokens in flight), 11.84x without.
        let budget = (82.36 * f64::from(1u32 << 30)) as u64;
        for (in_flight, logged) in [(2 * 8192, 8.19), (8192, 11.84)] {
            let options = KvAccountingOptions {
                max_in_flight_tokens: Some(in_flight),
                ..Default::default()
            };
            let accounting = KvAccounting::resolve(&layout, options, budget).unwrap();
            let concurrency = accounting.concurrency_at(1 << 20);
            assert!(
                (concurrency / logged - 1.0).abs() < 0.005,
                "{concurrency} vs {logged}"
            );
        }
    }

    #[test]
    fn ep_groups_without_collectives_uneven_shards_or_off_nvlink_fail() {
        let routing = RoutingDistribution::uniform(NUM_EXPERTS);
        for ep_size in [0, 1, 3, 6] {
            assert!(check_deployment(&parallel(ep_size, "NVIDIA H200"), &routing).is_err());
        }
        let mut multi_node = parallel(8, "NVIDIA H200");
        multi_node.nvl_num_gpu = 4;
        assert!(check_deployment(&multi_node, &routing).is_err());
    }
}
