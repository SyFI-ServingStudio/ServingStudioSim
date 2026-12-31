//! GLM-5.4's checkpoint: 78 layers with a middle span that runs more than once.
//!
//! ```text
//! prelude (26) → loop span (28) × 2 cycles → coda (24)
//! ```
//! A gate reads the stream that enters a cycle; the cycle's change is scaled by it. A later cycle reuses the weights and the top-k of
//! the first one. It attends to two caches: the first cycle's, at that top-k, and its own, over a short window.

use std::path::Path;

use anyhow::{ensure, Context, Result};
use kernel::kernels::dsa_sparse_mla_attention::WINDOW_SLOTS;
use kernel::Dim;
use serde::Deserialize;

/// Layers are the checkpoint's own, each counted once; `schedule` says how often they run.
#[derive(Clone, Debug)]
pub struct Glm54ModelCfg {
    pub hidden_dim: Dim,
    pub dense_intermediate_dim: Dim,
    pub num_attention_heads: Dim,
    pub q_lora_rank: Dim,
    pub kv_lora_rank: Dim,
    pub qk_nope_head_dim: Dim,
    pub rope_dim: Dim,
    pub v_head_dim: Dim,
    pub num_index_heads: Dim,
    pub index_head_dim: Dim,
    pub index_top_k: u32,
    pub max_context: Dim,
    pub num_experts: Dim,
    pub router_top_k: u32,
    pub moe_intermediate_dim: Dim,
    pub num_shared_experts: u32,
    pub vocab_size: Dim,
    pub num_layers: u32,
    /// Layers that compute their own top-k; the others share an earlier layer's.
    pub full_index_layers: Vec<u32>,
    /// `dense` or `sparse` (MoE), by layer.
    pub mlp_layer_types: Vec<String>,
    pub schedule: LoopSchedule,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoopSchedule {
    pub prelude_layers: u32,
    pub loop_layers: u32,
    pub coda_layers: u32,
    pub cycles: u32,
    /// Tokens a later cycle keeps in its own cache.
    pub window: u32,
}

/// The part of a forward that a layer runs in. Between two of them the residual stream is summed up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Region {
    Prelude,
    /// The loop span, for this time (from 0).
    Cycle(u32),
    Coda,
}

/// One execution of a layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerVisit {
    /// The checkpoint layer whose weights run.
    pub layer: u32,
    pub region: Region,
}

impl LayerVisit {
    /// Reuses the selection of the layer's first visit, and keeps only a window of KV.
    pub fn repeats_layer(&self) -> bool {
        matches!(self.region, Region::Cycle(cycle) if cycle > 0)
    }
}

impl LoopSchedule {
    /// Every layer execution of one forward, in order.
    pub fn visits(&self) -> Vec<LayerVisit> {
        let (start, end) = (self.prelude_layers, self.prelude_layers + self.loop_layers);
        let mut regions = vec![(0..start, Region::Prelude)];
        regions.extend((0..self.cycles).map(|cycle| (start..end, Region::Cycle(cycle))));
        regions.push((end..end + self.coda_layers, Region::Coda));
        regions.into_iter().flat_map(|(layers, region)| layers.map(move |layer| LayerVisit { layer, region })).collect()
    }

    /// Layer executions that keep only a window of KV.
    pub fn windowed_visits(&self) -> u32 {
        self.loop_layers * (self.cycles - 1)
    }
}

#[derive(Deserialize)]
struct JsonCheckpoint {
    architectures: Vec<String>,
    text_config: JsonText,
}

#[derive(Deserialize)]
struct JsonText {
    model_type: String,
    dtype: String,
    hidden_size: u32,
    intermediate_size: u32,
    num_hidden_layers: u32,
    mlp_layer_types: Vec<String>,
    indexer_types: Vec<String>,
    num_attention_heads: u32,
    q_lora_rank: u32,
    kv_lora_rank: u32,
    qk_nope_head_dim: u32,
    qk_rope_head_dim: u32,
    v_head_dim: u32,
    index_n_heads: u32,
    index_head_dim: u32,
    index_topk: u32,
    max_position_embeddings: u32,
    n_routed_experts: u32,
    num_experts_per_tok: u32,
    moe_intermediate_size: u32,
    n_shared_experts: u32,
    scoring_func: String,
    n_group: u32,
    topk_group: u32,
    routed_scaling_factor: f64,
    vocab_size: u32,
    loop_prelude_layers: u32,
    loop_layers: u32,
    loop_coda_layers: u32,
    loop_cycles: u32,
    loop_swa_window: u32,
}

impl Glm54ModelCfg {
    /// Executions of a MoE layer in one forward; a routing capture has one entry for each.
    pub fn moe_visits(&self) -> u32 {
        self.schedule.visits().iter().filter(|visit| self.mlp_layer_types[visit.layer as usize] == "sparse").count() as u32
    }

    pub fn from_json(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        parse(&text).with_context(|| format!("validating {}", path.display()))
    }
}

fn parse(text: &str) -> Result<Glm54ModelCfg> {
    let checkpoint: JsonCheckpoint = serde_json::from_str(text).context("parsing JSON")?;
    ensure!(checkpoint.architectures == ["GlmLoopForConditionalGeneration"], "architectures must be [GlmLoopForConditionalGeneration]");
    let raw = checkpoint.text_config;
    ensure!(raw.model_type == "glm_loop_text", "model_type must be glm_loop_text");
    ensure!(raw.dtype == "bfloat16", "dtype must be bfloat16");
    // What the routing rule prices (ffn.rs).
    ensure!(raw.scoring_func == "sigmoid" && raw.n_group == 1 && raw.topk_group == 1 && raw.routed_scaling_factor == 2.5,
        "the router must score with a sigmoid, use one group and scale the output by 2.5");
    let schedule = LoopSchedule {
        prelude_layers: raw.loop_prelude_layers,
        loop_layers: raw.loop_layers,
        coda_layers: raw.loop_coda_layers,
        cycles: raw.loop_cycles,
        window: raw.loop_swa_window,
    };
    let layer_count = raw.num_hidden_layers;
    ensure!(schedule.cycles > 0 && schedule.loop_layers > 0, "the loop must have layers and cycles");
    ensure!(schedule.prelude_layers > 0 && schedule.coda_layers > 0, "the loop must have a layer before it and one after it");
    ensure!(schedule.window == WINDOW_SLOTS, "the later cycles' window must be the {WINDOW_SLOTS} tokens the decode kernel is measured with, got {}", schedule.window);
    ensure!(schedule.prelude_layers + schedule.loop_layers + schedule.coda_layers == layer_count, "prelude, loop and coda must add up to {layer_count} layers");
    for (name, kinds, allowed) in [("mlp_layer_types", &raw.mlp_layer_types, ["dense", "sparse"]), ("indexer_types", &raw.indexer_types, ["full", "shared"])] {
        ensure!(kinds.len() == layer_count as usize, "{name} must have {layer_count} entries");
        ensure!(kinds.iter().all(|kind| allowed.contains(&kind.as_str())), "{name} must be one of {allowed:?}");
    }
    ensure!(raw.indexer_types[0] == "full", "the first layer must compute its own top-k");
    let full_index_layers = (0..layer_count).filter(|&layer| raw.indexer_types[layer as usize] == "full").collect();
    Ok(Glm54ModelCfg {
        hidden_dim: Dim::param("hidden_size", raw.hidden_size),
        dense_intermediate_dim: Dim::param("intermediate_size", raw.intermediate_size),
        num_attention_heads: Dim::param("num_attention_heads", raw.num_attention_heads),
        q_lora_rank: Dim::param("q_lora_rank", raw.q_lora_rank),
        kv_lora_rank: Dim::param("kv_lora_rank", raw.kv_lora_rank),
        qk_nope_head_dim: Dim::param("qk_nope_head_dim", raw.qk_nope_head_dim),
        rope_dim: Dim::param("qk_rope_head_dim", raw.qk_rope_head_dim),
        v_head_dim: Dim::param("v_head_dim", raw.v_head_dim),
        num_index_heads: Dim::param("index_n_heads", raw.index_n_heads),
        index_head_dim: Dim::param("index_head_dim", raw.index_head_dim),
        index_top_k: raw.index_topk,
        max_context: Dim::param("max_position_embeddings", raw.max_position_embeddings),
        num_experts: Dim::param("n_routed_experts", raw.n_routed_experts),
        router_top_k: raw.num_experts_per_tok,
        moe_intermediate_dim: Dim::param("moe_intermediate_size", raw.moe_intermediate_size),
        num_shared_experts: raw.n_shared_experts,
        vocab_size: Dim::param("vocab_size", raw.vocab_size),
        num_layers: layer_count,
        full_index_layers,
        mlp_layer_types: raw.mlp_layer_types,
        schedule,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_checkpoint_runs_106_layers_from_78() {
        let model = Glm54ModelCfg::from_json(&model_testing::test_support::config_file("glm54_nvfp4.json")).unwrap();
        let visits = model.schedule.visits();
        assert_eq!((visits.len(), model.num_layers), (106, 78));
        assert_eq!(model.moe_visits(), 103);
        assert_eq!(visits.iter().filter(|visit| visit.repeats_layer()).count() as u32, model.schedule.windowed_visits());
        assert_eq!(visits[53], LayerVisit { layer: 53, region: Region::Cycle(0) });
        assert_eq!(visits[54], LayerVisit { layer: 26, region: Region::Cycle(1) });
        assert_eq!(visits[81], LayerVisit { layer: 53, region: Region::Cycle(1) });
        assert_eq!(visits[82], LayerVisit { layer: 54, region: Region::Coda });
        assert_eq!(model.full_index_layers.len(), 21);
        // The loop span starts on a layer with an indexer, so a cycle never needs the prelude's top-k.
        assert!(model.full_index_layers.contains(&model.schedule.prelude_layers));
    }

    /// Catches a layout the program would panic on or leave a gate out of, and a window with no measured rows.
    #[test]
    fn unsupported_loops_are_refused() {
        let text = std::fs::read_to_string(model_testing::test_support::config_file("glm54_nvfp4.json")).unwrap();
        let refusal = |fields: &[(&str, u32)]| {
            let mut json: serde_json::Value = serde_json::from_str(&text).unwrap();
            for &(name, value) in fields {
                json["text_config"][name] = value.into();
            }
            parse(&json.to_string()).unwrap_err().to_string()
        };
        assert!(refusal(&[("loop_prelude_layers", 0), ("loop_coda_layers", 50)]).contains("a layer before it"));
        assert!(refusal(&[("loop_prelude_layers", 50), ("loop_coda_layers", 0)]).contains("one after it"));
        assert!(refusal(&[("loop_swa_window", 256)]).contains("window must be the 128 tokens"));
    }
}
