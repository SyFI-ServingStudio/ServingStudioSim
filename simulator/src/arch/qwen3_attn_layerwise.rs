//! `qwen3_attn_layerwise` — L4 attn-side model_arch for AFD (attention-FFN
//! disaggregation) of a Qwen3-MoE decoder. This is the attn pool's half of the
//! `qwen3_moe_dp_attn_ep_ffn` split: it owns ONLY the per-layer attention
//! kernel(s) — the moesim-faithful cut (`ref/moesim-rs`). Everything else
//! (input_norm / qkv / o_proj / tp_allreduce / router / MoE / embed / lm_head)
//! lives on the ffn side (`qwen3_ffn_moe_layerwise`).
//!
//! **One model instance = one DP shard.** A DP shard is `attn_tp_size` head-
//! parallel ranks with its own KV cache and its own request stream — the natural
//! attn-worker unit. Data parallelism (the unified arch's
//! `num_dp_groups = ep_size / attn_tp_size`) is the attn POOL running that many
//! independent workers (its `replicas`), NOT a fan-out inside one model; the pool
//! synchronizes the shards per layer before the ffn dispatch. So the cost here is
//! a single attention:
//!
//! ```text
//! attn   // this shard's tokens (prefill chunks + decode kv-lens)
//! ```
//!
//! The attention kernel uses the standard head-parallel split
//! (`num_qo_heads / attn_tp_size`, `num_kv_heads / attn_tp_size`) via the shared
//! `AttnBlockTpWorklet`. This arch is self-contained — it does NOT depend on the
//! unified `qwen3_moe_dp_attn_ep_ffn` arch (the AFD sides are independent).
//!
//! Comm: this side emits `attn_to_ffn_bytes_per_token` (the attention output,
//! `q_dim · bpe`) per token to the ffn side; the ffn side emits the QKV
//! projection back (`(q_dim + 2·kv_dim) · bpe`).

use crate::arch::contract::{AttnArchInput, AttnLayerwiseModel};
use crate::arch::kv_layout::{
    gqa_kv_bytes_per_token, gqa_placement, KvCacheLayout, KvCachePart, KvPrecision,
};
use crate::arch::moe_model_cfg::MoeModelCfg;
use crate::op::attention::{
    FlashInferAttentionConfig, FlashInferAttentionInput, FlashInferAttentionOp,
};
use crate::timing::{
    BuildError, CostManifestDoc, CostNode, CostTree, CostTreeBuilder, Dim, Evaluator, FlatCostNode,
    LeafMetrics, PerfApiBridge, SlotInput,
};

// Backend / fabric policy for this arch's attention block. Local copy — the AFD
// archs are self-contained (no shared arch-level config).
// GEMM backends (qkv/o_proj) are chosen by dtype via
// `model.single_gemm_backends()`.
// (torch / deepgemm). NOTE: only the `.attn` sub-kernel of the resolved block is
// used on this AFD attn side, so these GEMM fields feed the head-split resolve
// but do not reach the cost path here (the ffn side owns qkv/o_proj cost).
// See llama3_dense: FlashInfer impls registered under fa2/fa3, not "flashinfer".
const ATTN_BACKENDS: &[&str] = &["fa2", "fa3"];
// nccl + nvshmem: the cost engine evals both and keeps the faster per op
// (best-of-N), so listing both models whichever the real deployment would use.

/// Build this arch's attention-block config from the model dims + `attn_tp_size`.
/// Only the attention sub-kernel of the resolved block is used by this arch; the
/// norm/gemm/allreduce fields feed `AttnBlockTpWorklet`'s head-split resolve and
/// are otherwise unused here.
fn attention_config(
    model: &MoeModelCfg,
    attn_tp_size: u16,
    gpu_name: &str,
) -> FlashInferAttentionConfig {
    let tp_size = u32::from(attn_tp_size);
    assert!(tp_size > 0, "attn_tp_size must be non-zero");
    assert_eq!(model.num_qo_heads.get() % tp_size, 0);
    assert_eq!(model.num_kv_heads.get() % tp_size, 0);
    FlashInferAttentionConfig {
        backends: ATTN_BACKENDS.to_vec(),
        gpu_name: gpu_name.to_string(),
        num_qo_heads: model.num_qo_heads.clone() / Dim::param("attn_tp", tp_size),
        num_kv_heads: model.num_kv_heads.clone() / Dim::param("attn_tp", tp_size),
        head_dim: model.head_dim.clone(),
        dtype: model.dtype,
        fp8: model.fp8,
        kv_cache_append_backends: vec!["vllm_cuda"],
        kv_cache_block_size: 16,
        kv_cache_layout: "NHD".to_string(),
        kv_scale_granularity: "tensor".to_string(),
    }
}

/// Attn-side numeric parallel input. `attn_tp_size` shards the attention heads
/// across the ranks of one DP shard (the model instance = one shard, spanning
/// `attn_tp_size` GPUs). The DP-shard count lives on the pool (`replicas`), not
/// here.
#[derive(Clone, Debug)]
pub struct Qwen3AttnParallel {
    pub attn_tp_size: u16,
    pub gpu_name: String,
}

/// Raw config: the (shared) attn-block config + scalars the cost/comm path needs.
pub struct Qwen3AttnLayerwiseConfigs {
    pub attn: FlashInferAttentionConfig,
    pub num_layers: u32,
    pub attn_tp_size: u16,
    pub kv_cache_part: KvCachePart,
    pub attn_to_ffn_bytes_per_token: Dim,
}

/// Post-resolve aggregate: the attn-block partition (only `.attn` is built) +
/// scalars carried through unchanged.
pub struct Qwen3AttnLayerwiseResolved {
    pub attn: FlashInferAttentionConfig,
    pub num_layers: u32,
    pub attn_tp_size: u16,
    pub kv_cache_part: KvCachePart,
    pub attn_to_ffn_bytes_per_token: Dim,
}

pub struct Qwen3AttnLayerwiseModel {
    pub name: String,
    pub num_layers: u32,
    pub attn_tp_size: u16,
    pub kv_cache_part: KvCachePart,
    pub attn_to_ffn_bytes_per_token: Dim,
    pub attn: FlashInferAttentionOp,
    /// This shard's per-layer attention cost tree (a single `attn`), compiled once
    /// + flattened. Layer-homogeneous — every layer sees the same batch within an
    /// iteration, so one compiled tree serves all layers.
    attn_flat: Vec<FlatCostNode>,
    attn_n_slots: usize,
}

pub fn build_configs(
    model: &MoeModelCfg,
    parallel: &Qwen3AttnParallel,
) -> Qwen3AttnLayerwiseConfigs {
    assert!(parallel.attn_tp_size > 0, "attn_tp_size must be non-zero");
    // attn → ffn handoff ships the (fp8-castable) attention output → compute dtype
    // width, matching the ffn side's `ffn_to_attn` handoff (both fp8 in an fp8 run).
    let dtype_bytes = model.compute_dtype().size_bytes();
    let bytes = Dim::param("bytes", dtype_bytes);
    Qwen3AttnLayerwiseConfigs {
        attn: attention_config(model, parallel.attn_tp_size, &parallel.gpu_name),
        num_layers: model.num_layers,
        attn_tp_size: parallel.attn_tp_size,
        // Per-token KV bytes over the attention TP group: 2 (k+v) × kv_heads ×
        // head_dim × kv_dtype × layers.
        kv_cache_part: KvCachePart::per_token(
            "gqa",
            gqa_kv_bytes_per_token(
                u64::from(model.num_layers),
                u64::from(model.num_kv_heads.get()),
                u64::from(model.head_dim.get()),
                u64::from(model.head_dim.get()),
                u64::from(model.kv_dtype.size_bytes()),
            ),
            KvPrecision::of(model.kv_dtype),
        )
        .placed(gqa_placement(
            u64::from(model.num_kv_heads.get()),
            u64::from(parallel.attn_tp_size),
        )),
        // attn → ffn handoff: the attention output, q_dim · bpe per token.
        attn_to_ffn_bytes_per_token: model.num_qo_heads.clone()
            * model.head_dim.clone()
            * bytes.clone(),
    }
}

pub fn resolve_configs(cfgs: &Qwen3AttnLayerwiseConfigs) -> Qwen3AttnLayerwiseResolved {
    Qwen3AttnLayerwiseResolved {
        attn: cfgs.attn.clone(),
        num_layers: cfgs.num_layers,
        attn_tp_size: cfgs.attn_tp_size,
        kv_cache_part: cfgs.kv_cache_part.clone(),
        attn_to_ffn_bytes_per_token: cfgs.attn_to_ffn_bytes_per_token.clone(),
    }
}

pub fn build(
    model_name: String,
    resolved: Qwen3AttnLayerwiseResolved,
    bridge: &PerfApiBridge,
) -> Result<Qwen3AttnLayerwiseModel, BuildError> {
    let attn = FlashInferAttentionOp::build(format!("{model_name}.attn"), resolved.attn, bridge)?;
    let mut model = Qwen3AttnLayerwiseModel {
        name: model_name,
        num_layers: resolved.num_layers,
        attn_tp_size: resolved.attn_tp_size,
        kv_cache_part: resolved.kv_cache_part,
        attn_to_ffn_bytes_per_token: resolved.attn_to_ffn_bytes_per_token,
        attn,
        attn_flat: Vec::new(),
        attn_n_slots: 0,
    };
    let tree = model.attn_cost_tree();
    model.attn_flat = tree.flatten();
    model.attn_n_slots = tree.n_slots();
    // Build-time cost-tree printout, mirroring the iter-wise archs' `[build] cost
    // tree` line. The attn side has a single per-layer tree (attention only).
    tracing::info!(
        "[build] {} cost tree [attn] ({} leaf slots):\n{}",
        model.name,
        tree.n_slots(),
        tree.describe()
    );
    Ok(model)
}

impl Qwen3AttnLayerwiseModel {
    /// Per-layer attention cost STRUCTURE for one DP shard: a single `attn` subtree
    /// over this shard's tokens. `compile` mints its slots; `attn_cost` fills them
    /// in the same order.
    fn attn_cost_tree(&self) -> CostTree {
        let mut b = CostTreeBuilder::new();
        // Label the root with the arch identity (like the iter-wise archs), so the
        // manifest's `node_labels[0]` names the arch in the breakdown/trace header.
        let root = CostNode::Labeled {
            label: format!(
                "{} [AFD attn (attn_tp={}), {} layers]",
                self.name, self.attn_tp_size, self.num_layers
            ),
            child: Box::new(self.attn.compile(&mut b)),
        };
        b.finish(root)
    }

    /// Shared body for [`attn_cost`](AttnLayerwiseModel::attn_cost) and its
    /// `*_with_inputs` sibling: fill `slots` over this shard's attention, optionally
    /// capturing each leaf's input into `inputs`, then aggregate. `layer_idx` does
    /// not change the cost (every layer sees the same batch within an iteration).
    fn attn_eval(
        &self,
        batch: &AttnArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: Option<&mut Vec<SlotInput>>,
    ) -> LeafMetrics {
        assert_eq!(
            batch.groups.len(),
            1,
            "AFD attn worker computes one DP shard — expects exactly one group"
        );
        slots.clear();
        slots.resize(self.attn_n_slots, LeafMetrics::ZERO);
        let mut ev = match inputs {
            Some(inp) => {
                inp.clear();
                Evaluator::with_inputs(slots, inp)
            }
            None => Evaluator::new(slots),
        };
        let g = &batch.groups[0];
        self.attn.eval(
            &FlashInferAttentionInput {
                prefill_chunk_pairs: g.prefill_chunk_pairs.clone(),
                decode_kv_lens: g.decode_kv_lens.clone(),
            },
            &mut ev,
        );
        debug_assert_eq!(
            ev.filled(),
            self.attn_n_slots,
            "eval cursor must fill every slot"
        );
        CostTree::aggregate(&self.attn_flat, slots, scratch)
    }
}

impl AttnLayerwiseModel for Qwen3AttnLayerwiseModel {
    fn num_layers(&self) -> u32 {
        self.num_layers
    }

    /// One attn worker = one DP shard, spanning `attn_tp_size` head-parallel ranks.
    /// (`num_attn_dp_groups` stays the trait default of 1; the DP-shard count is a
    /// pool concern, not the model's.)
    fn gpus_per_replica(&self) -> u16 {
        self.attn_tp_size
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        KvCacheLayout::new().with_part(self.kv_cache_part.clone())
    }

    fn attn_to_ffn_bytes_per_token(&self) -> u64 {
        self.attn_to_ffn_bytes_per_token.get() as u64
    }

    /// One `attn` section — this shard's per-layer attention CostTree. Recompiled
    /// once here (only at logger open), not on the per-layer cost path.
    fn cost_log_manifest(&self) -> CostManifestDoc {
        CostManifestDoc::single("attn", self.attn_cost_tree().manifest())
    }

    fn attn_cost(
        &self,
        _layer_idx: usize,
        batch: &AttnArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
    ) -> LeafMetrics {
        self.attn_eval(batch, slots, scratch, None)
    }

    fn attn_cost_with_inputs(
        &self,
        _layer_idx: usize,
        batch: &AttnArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>,
    ) -> LeafMetrics {
        self.attn_eval(batch, slots, scratch, Some(inputs))
    }
}
