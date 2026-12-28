//! What the GLM-5.2 tensor-parallel programs launch, record and refuse, against numbers from the checkpoint, engine logs and hand
//! counts. The helpers serve the other `*_program_tests` files.

use serde_json::{json, Value};

use crate::contract::kv_layout::KvCacheLayout;
use crate::contract::SpeculativeUnifiedModel;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::routing::RoutingDistribution;
use crate::timing::{BuildError, CostTree, PerfApiBridge};
use crate::unison::compile::LayerFolding;
use crate::unison::model::test_support::{config_values, group, iteration, slot_multipliers, Evaluated};
use crate::unison::model::dflash2_draft::Dflash2DraftChain;

use super::config::Glm52MtpMode;
use super::tensor_parallel::{self, Dflash2Deployment, MtpDeployment, UnisonGlm52TpModel};
use super::tests::{evaluate_speculative, model_cfg, speculative_group, speculative_iteration, Routing, BODY_LAYERS, GPU};
use super::vllm_rules::Glm52VllmNvfp4DsaMoeParallel;

fn parallel(rank_count: u16, max_model_len: u32) -> Glm52VllmNvfp4DsaMoeParallel {
    Glm52VllmNvfp4DsaMoeParallel { ep_size: rank_count, nvl_num_gpu: rank_count, max_model_len, gpu_name: GPU.to_string() }
}

/// Launches per iteration of the slots that `matches(kind, config)` accepts.
pub(super) fn launches(tree: &CostTree, matches: impl Fn(&str, &Value) -> bool) -> u64 {
    tree.slots.iter().zip(slot_multipliers(tree)).filter(|(slot, _)| matches(&slot.kind, &config_values(&slot.kernel_config))).map(|(_, times)| times).sum()
}

/// Whether the slot belongs to this call of the model "glm" (`glm.<call>`, or a leaf of it).
fn is_call(slot_name: &str, call: &str) -> bool {
    slot_name.strip_prefix("glm.").and_then(|name| name.strip_prefix(call)).is_some_and(|leaf| leaf.is_empty() || leaf.starts_with('.'))
}

fn distinct(mut values: Vec<Value>) -> Vec<Value> {
    values.sort_by_key(Value::to_string);
    values.dedup();
    values
}

/// The different kernel configs a call launches.
pub(super) fn call_configs(tree: &CostTree, call: &str) -> Vec<Value> {
    distinct(tree.slots.iter().filter(|slot| is_call(&slot.name, call)).map(|slot| config_values(&slot.kernel_config)).collect())
}

/// The different Inputs a call records.
pub(super) fn call_inputs(evaluated: &Evaluated, call: &str) -> Vec<Value> {
    distinct(evaluated.tree.slots.iter().zip(&evaluated.inputs).filter(|(slot, _)| is_call(&slot.name, call)).map(|(_, input)| input.clone()).collect())
}

/// (n, k) of a call's GEMM, the same in every layer.
pub(super) fn gemm_shape(tree: &CostTree, call: &str) -> (u64, u64) {
    let shapes = distinct(call_configs(tree, call).iter().map(|config| json!([config["n"], config["k"]])).collect());
    assert_eq!(shapes.len(), 1, "{call}: {shapes:?}");
    (shapes[0][0].as_u64().unwrap(), shapes[0][1].as_u64().unwrap())
}

fn unison(parallel: &Glm52VllmNvfp4DsaMoeParallel) -> Result<UnisonGlm52TpModel, BuildError> {
    tensor_parallel::build("glm".to_string(), &model_cfg(), parallel, &Routing::Uniform.demand(0..BODY_LAYERS, 1, 4), LayerFolding::AllIdentical, &PerfApiBridge::structure_only())
}

fn unison_mtp(parallel: &Glm52VllmNvfp4DsaMoeParallel, draft_tokens: u32, mode: Glm52MtpMode) -> Result<UnisonGlm52TpModel, BuildError> {
    let demand = |layers, group_size| Routing::Uniform.demand(layers, group_size, 4);
    let mtp_layer = BODY_LAYERS..BODY_LAYERS + 1;
    let mtp = MtpDeployment { draft_tokens, mode, first_demand: demand(mtp_layer.clone(), draft_tokens + 1), recurrent_demand: demand(mtp_layer, 1) };
    tensor_parallel::build_speculative("glm".to_string(), &model_cfg(), parallel, &demand(0..BODY_LAYERS, draft_tokens + 1), &mtp, LayerFolding::AllIdentical, &PerfApiBridge::structure_only())
}

fn unison_dflash2(rank_count: u16, sliding_window: u32) -> UnisonGlm52TpModel {
    let dflash2 = Dflash2Deployment { draft_tokens: 7, sliding_window, chain: Dflash2DraftChain::default() };
    tensor_parallel::build_dflash2("glm".to_string(), &model_cfg(), &parallel(rank_count, 131_072), &Routing::Uniform.demand(0..BODY_LAYERS, 8, rank_count), &dflash2,
        LayerFolding::AllIdentical, &PerfApiBridge::structure_only()).unwrap()
}

#[test]
fn refuses_deployments_it_cannot_split() {
    assert!(unison(&parallel(4, 8_192)).is_ok());
    // One rank has no peer to split with; 3 divides neither the 256 experts nor the 64 heads; the checkpoint has 1_048_576 positions.
    for (rank_count, max_model_len) in [(0, 8_192), (1, 8_192), (3, 8_192), (4, 0), (4, 1_048_577)] {
        assert!(unison(&parallel(rank_count, max_model_len)).is_err(), "tp{rank_count} max_model_len={max_model_len}");
    }
    let refusal = |nvl_num_gpu, demand: &ExpertDemand| {
        let parallel = Glm52VllmNvfp4DsaMoeParallel { nvl_num_gpu, ..parallel(4, 8_192) };
        tensor_parallel::build("glm".to_string(), &model_cfg(), &parallel, demand, LayerFolding::AllIdentical, &PerfApiBridge::structure_only()).err().map(|error| error.to_string())
    };
    let demand = Routing::Uniform.demand(0..BODY_LAYERS, 1, 4);
    assert_eq!(refusal(2, &demand), None);
    for nvl_num_gpu in [0, 3, 8] {
        assert!(refusal(nvl_num_gpu, &demand).unwrap().contains("must be a positive divisor of ep_size 4"), "nvl_num_gpu={nvl_num_gpu}");
    }
    let too_few = ExpertDemand::popularity(&RoutingDistribution::uniform(128), 42);
    assert!(refusal(4, &too_few).unwrap().contains("covers 128 experts, but the model has 256"));
    assert!(unison_mtp(&parallel(4, 8_192), 1, Glm52MtpMode::FullIndex).is_ok());
    assert!(unison_mtp(&parallel(4, 8_192), 0, Glm52MtpMode::FullIndex).is_err());
    assert!(unison_mtp(&parallel(4, 8_192), 1, Glm52MtpMode::Off).is_err());
}

/// The MTP head is the same `ParallelLMHead` as the main one: billing it whole charges each rank for every other rank's logits.
#[test]
fn both_lm_heads_split_the_vocabulary() {
    for rank_count in [2_u16, 4, 8] {
        let model = unison_mtp(&parallel(rank_count, 8_192), 1, Glm52MtpMode::FullIndex).unwrap();
        let tree = model.forward.tree();
        // vocab_size 154_880, hidden_size 6144 (config.json); hidden is not split.
        for call in ["lm_head", "mtp.lm_head"] {
            assert_eq!(gemm_shape(tree, call), (154_880 / u64::from(rank_count), 6144), "tp{rank_count} {call}");
        }
        assert_eq!(launches(tree, |kind, config| kind == "single_gemm" && config["n"] == 154_880), 0);
    }
}

/// The checkpoint leaves the MTP layer's experts out of NVFP4, so they run bf16 and nothing quantizes their input.
#[test]
fn mtp_experts_are_bf16() {
    let launches_of = |model: UnisonGlm52TpModel| ["bf16_fused_moe", "nvfp4_fused_moe", "nvfp4_quant"].map(|kind| launches(model.forward.tree(), |slot_kind, _| slot_kind == kind));
    // Four ranks; 75 of the 78 body layers have experts, the MTP layer is one more.
    assert_eq!(launches_of(unison_mtp(&parallel(4, 8_192), 1, Glm52MtpMode::FullIndex).unwrap()), [4, 75 * 4, 75 * 4]);
    assert_eq!(launches_of(unison(&parallel(4, 8_192)).unwrap()), [0, 75 * 4, 75 * 4]);
}

/// Five draft tokens: the first MTP pass runs over the six verify rows of each request, the four recurrent passes over one.
#[test]
fn only_the_first_draft_pass_is_as_wide_as_the_verify() {
    for (mode, recurrent_topk) in [(Glm52MtpMode::IndexShare, 0), (Glm52MtpMode::FullIndex, 4 * 4)] {
        let model = unison_mtp(&parallel(4, 8_192), 5, mode).unwrap();
        let count = |kind: &str, field: &str, value: Value| launches(model.forward.tree(), |slot_kind, config| slot_kind == kind && config[field] == value);
        // On four ranks, the 21 body layers with their own index and the MTP layer.
        assert_eq!(count("dsa_persistent_topk_decode", "next_n", 6.into()), (21 + 1) * 4, "{mode:?}");
        assert_eq!(count("dsa_persistent_topk_decode", "next_n", 1.into()), recurrent_topk, "{mode:?}");
        assert_eq!(count("dsa_sparse_mla_attention", "valid_counts_pattern", json!({"speculative_groups": {"group_size": 6}})), (78 + 1) * 4, "{mode:?}");
        assert_eq!(count("dsa_sparse_mla_attention", "valid_counts_pattern", "uniform_full".into()), 4 * 4, "{mode:?}");
    }
}

/// The indexer scores every request against its own KV: four requests holding 404 tokens cost 101 each, not the longest 190.
#[test]
fn decode_contexts_are_billed_by_what_the_batch_holds() {
    let model = unison(&parallel(4, 8_192)).unwrap();
    let evaluated = Evaluated::iterwise(&model, model.forward.tree().clone(), &iteration(1, &[group(&[], &[12, 190, 12, 190])]));
    for call in ["indexer.decode_logits", "indexer.decode_topk"] {
        assert_eq!(call_inputs(&evaluated, call), [json!({"batch_size": 4, "context_len": 101})], "{call}");
    }
    // The sparse attention adds the mean absolute deviation: 101 + 89.
    assert_eq!(call_inputs(&evaluated, "attention.sparse_decode"), [json!({"context_lens": [12, 190, 12, 190], "decode_next_n": 1, "projected_context": 190})]);
    assert_eq!(call_inputs(&evaluated, "attention.index_remap"), [json!({"num_queries": 4, "total_valid_count": 404, "workspace_query_rows": 0})]);
}

/// Each row reads min(its causal position, 2048) index entries; no request or row is dropped or merged.
#[test]
fn index_remap_counts_every_row_it_reads() {
    let remap = |num_queries: u32, total_valid_count: u64| json!({"num_queries": num_queries, "total_valid_count": total_valid_count, "workspace_query_rows": 0});
    let model = unison_mtp(&parallel(4, 131_072), 1, Glm52MtpMode::FullIndex).unwrap();
    let batch = speculative_iteration(1, vec![speculative_group(&[(120, 8), (240, 16)], &[(600, 2), (600, 2)])]);
    let evaluated = evaluate_speculative(&model, model.forward.tree().clone(), &batch);
    let total = 2 * (599 + 600) + (121..=128).sum::<u64>() + (241..=256).sum::<u64>();
    assert!(call_inputs(&evaluated, "attention.index_remap").contains(&remap(28, total)));

    let model = unison(&parallel(4, 131_072)).unwrap();
    let cases = [
        (group(&[(0, 1); 257], &[4_096; 1024]), remap(1_281, 1_024 * 2_048 + 257)),
        // 1 + 2 + ... + 2048, then 2048 for each later row; the second request's only row reads 1.
        (group(&[(0, 16_384), (0, 1)], &[]), remap(16_385, 2_048 * 2_049 / 2 + (16_384 - 2_048) * 2_048 + 1)),
    ];
    for (group, expected) in cases {
        let evaluated = Evaluated::iterwise(&model, model.forward.tree().clone(), &iteration(1, &[group]));
        assert_eq!(call_inputs(&evaluated, "attention.index_remap"), [expected]);
    }
}

/// DFlash2 splits its heads, FFN width and vocabulary over the ranks; the engine's `ReplicatedLinear` layers are whole on each rank.
#[test]
fn dflash2_splits_heads_and_widths_but_not_replicated_projections() {
    for ranks in [4_u64, 8] {
        let model = unison_dflash2(ranks as u16, 2_048);
        let tree = model.forward.tree();
        // 64 query heads and 8 KV heads of 128, hidden 6144, FFN width 12_288, six draft layers, vocabulary 154_880.
        let (query_width, kv_width) = (64 * 128 / ranks, 2 * 8 * 128 / ranks);
        let shapes = [
            ("fused_kv_proj", (6 * kv_width, 6144)),
            ("qkv_proj", (query_width + kv_width, 6144)),
            ("o_proj", (6144, query_width)),
            ("gate_up_proj", (2 * 12_288 / ranks, 6144)),
            ("down_proj", (6144, 12_288 / ranks)),
            ("lm_head", (154_880 / ranks, 6144)),
            // Six concatenated target hidden states in.
            ("aux_hidden_fc", (6144, 6 * 6144)),
            ("attn_conv_projection", (1_536, 6144)),
            ("mlp_conv_projection", (1_536, 6144)),
            ("hidden_projection", (256, 6144)),
        ];
        for (call, shape) in shapes {
            assert_eq!(gemm_shape(tree, &format!("dflash2.{call}")), shape, "tp{ranks} {call}");
        }
        let attention = &call_configs(tree, "dflash2.attention")[0];
        assert_eq!((&attention["num_qo_heads"], &attention["num_kv_heads"]), (&json!(64 / ranks), &json!(8 / ranks)));
        for call in ["dflash2.context_kv_append", "dflash2.query_kv_append"] {
            assert_eq!(call_configs(tree, call)[0]["num_kv_heads"], 8 / ranks, "tp{ranks} {call}");
        }
    }
}

/// The window bounds what the draft attends to, not what it stores: vLLM cannot unify the draft's page size with the MLA latent's, so
/// it allocates the draft layers "as full attention for cache allocation". At 131_072 tokens a 2048 window would hide 64x of it.
#[test]
fn dflash2_kv_capacity_matches_the_engine_log() {
    use crate::worker::kv::{KvAccounting, KvAccountingOptions};
    for sliding_window in [512, 131_072] {
        let layout = SpeculativeUnifiedModel::kv_cache_layout(&unison_dflash2(4, sliding_window));
        // Six layers x 8 KV heads x 128 x (K and V), FP8, over the four ranks.
        let draft_bytes = 6 * 8 * 128 * 2;
        let draft = KvCacheLayout { parts: layout.parts.iter().filter(|part| part.name == "dflash2_draft").cloned().collect(), ..layout.clone() };
        assert_eq!(draft.per_token_bytes(), draft_bytes);
        // Each rank stores the 78 latents and the 21 index keys whole.
        assert_eq!(layout.per_token_bytes(), 4 * (78 * 576 + 21 * 132) + draft_bytes);
        // vLLM's GLM-5.3 DFlash2 logs at 131_072 tokens: "GPU KV cache size: 779,136 tokens ... 5.94x" with 36.84 GiB a rank.
        for (gib_per_rank, logged_tokens, logged_concurrency) in [(36.84, 779_136.0, 5.94), (43.17, 912_832.0, 6.96)] {
            let budget = (gib_per_rank * f64::from(1_u32 << 30)) as u64 * 4;
            let tokens = (budget / layout.per_token_bytes()) as f64;
            assert!((tokens / logged_tokens - 1.0).abs() < 0.005, "{tokens} vs {logged_tokens}");
            let accounting = KvAccounting::resolve(&layout, KvAccountingOptions { prefix_caching: true, ..Default::default() }, budget).unwrap();
            let concurrency = accounting.concurrency_at(131_072);
            assert!((concurrency / logged_concurrency - 1.0).abs() < 0.005, "{concurrency} vs {logged_concurrency}");
        }
    }
}
