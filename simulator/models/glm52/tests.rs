//! What the TP deployments refuse, the row limits their launches switch at, and the builders the other glm52 tests share. The numbers are
//! in `tests/golden/arch/deployments/glm52_*` and `glm53_vllm_*`.

use model_shared::iterwise::verify_capture_sizes;
use model_shared::routing::resolve_routing_source;
use model_shared::spec::RoutingKind;
use contract::{ArchGroupInput, SpeculativeArchGroupInput, SpeculativeArchInput, SpeculativeDecodeInput, SpeculativeUnifiedModel};
use crate::config::{Glm52ModelCfg, Glm52MtpMode};
use crate::vllm_rules::Glm52VllmNvfp4DsaMoeParallel;
use kernel::expert_demand::ExpertDemand;
use kernel::PerfApiBridge;
use language::batch::{IterationBatch, RowCountSource};
use language::compile::LayerFolding;
use model_testing::test_support::{call_inputs, config_file, contexts, group, hub_file, iteration, median_eval_us, median_us, Evaluated};
use model_shared::dflash2_draft::Dflash2DraftChain;

use crate::dflash2::Dflash2Deployment;
use crate::programs::tensor_parallel::{self, MtpDeployment, UnisonGlm52TpModel};

pub(crate) const GPU: &str = "NVIDIA B200";
const SNAPSHOT: &str = "c3f5ecaab0bbff757c64864bf2ec24f5e1f76b5c";
pub(crate) const BODY_LAYERS: usize = 75;

pub(crate) fn model_cfg() -> Glm52ModelCfg {
    Glm52ModelCfg::from_json(&config_file("glm52_nvfp4.json")).unwrap()
}

/// The deployment's expert routing evidence.
#[derive(Clone, Copy)]
pub(crate) enum Routing {
    Popularity(&'static str),
    Corpus(&'static str),
    /// No capture, for the tests without profile.db.
    Uniform,
}

impl Routing {
    /// layers is a range of the 75 sparse body layers plus the MTP layer; group_size is the consecutive rows per request.
    pub(crate) fn demand(self, layers: std::ops::Range<usize>, group_size: u32, rank_count: u16) -> ExpertDemand {
        let (kind, path) = match self {
            Routing::Corpus(path) => return ExpertDemand::corpus(&hub_file(&format!("{SNAPSHOT}/{path}")), group_size, layers).unwrap(),
            Routing::Popularity(path) => (RoutingKind::Popularity, Some(hub_file(&format!("{SNAPSHOT}/{path}")))),
            Routing::Uniform => (RoutingKind::Uniform, None),
        };
        let routing = resolve_routing_source(kind, None, 256, rank_count, BODY_LAYERS as u32, 8, path.as_deref()).unwrap();
        if layers.end <= BODY_LAYERS { ExpertDemand::popularity(&routing, layers.len() as u32) } else { ExpertDemand::popularity_summed(&routing) }
    }
}

fn parallel(rank_count: u16, max_model_len: u32) -> Glm52VllmNvfp4DsaMoeParallel {
    Glm52VllmNvfp4DsaMoeParallel { ep_size: rank_count, nvl_num_gpu: rank_count, max_model_len, gpu_name: GPU.to_string(), cudagraph_capture_sizes: Vec::new() }
}

// ───────────────────────── Without speculation ─────────────────────────

pub(crate) const POPULARITY_LONG: &str = "glm52_nvfp4/vllm/c32_long/capture/20260824/popularity.json";

fn build_iterwise(rank_count: u16, max_model_len: u32, routing: Routing, bridge: &PerfApiBridge) -> UnisonGlm52TpModel {
    let (model, parallel) = (model_cfg(), parallel(rank_count, max_model_len));
    let demand = routing.demand(0..BODY_LAYERS, 1, rank_count);
    tensor_parallel::build("glm".to_string(), &model, &parallel, &demand, LayerFolding::AllIdentical, bridge).unwrap()
}

/// vLLM packs short prefills into one indexer launch and slices a long one by its 512 MB logits budget; SGLang launches once per request.
#[test]
fn indexer_launches_follow_the_engine() {
    let batch = iteration(1, &[group(&[(500, 300), (260_000, 4_000), (7_000, 1_000), (100, 50)], &[])]);
    let launches = |evaluated: Evaluated| call_inputs(&evaluated, "indexer.prefill_logits", "prefill_query_key_pairs");
    let bridge = PerfApiBridge::structure_only().answering_misses();
    let vllm = build_iterwise(4, 1_048_576, Routing::Uniform, &bridge);
    // 2^27 / 264_000 = 508 rows in a slice.
    let mut slices = vec![[300, 800]];
    slices.extend((1..=7).map(|slice| [508, 260_000 + 508 * slice]));
    slices.extend([[444, 264_000], [1_050, 7_674]]);
    for pairs in launches(Evaluated::iterwise(&vllm, vllm.forward.tree().clone(), &batch)) {
        assert_eq!(pairs, serde_json::json!(slices));
    }
    let sglang = crate::programs::sglang_tensor_parallel::tests::build(4, 1_048_576, Routing::Uniform, &bridge);
    for pairs in launches(Evaluated::iterwise(&sglang, sglang.forward.tree().clone(), &batch)) {
        assert_eq!(pairs, serde_json::json!([[300, 800], [4_000, 264_000], [1_000, 8_000], [50, 150]]));
    }
}

/// vLLM runs the shared experts beside the routed ones up to 256 rows.
#[test]
fn shared_experts_leave_the_aux_stream_past_256_rows() {
    let overlap = crate::layers::ffn::MoeWeights::shared_experts_overlap(RowCountSource::Tokens);
    assert_eq!([256, 257].map(|rows| overlap.is_met(&IterationBatch { token_count: rows, ..Default::default() })), [true, false]);
}

/// The steps the timing tests run: 32 decodes, and prefills beside 40 decodes.
pub(crate) fn timed_batches() -> [(&'static str, ArchGroupInput); 2] {
    [("decode x32", group(&[], &contexts(32, 3_000))), ("mixed", group(&[(2_000, 3_000), (0, 77)], &contexts(40, 3_000)))]
}

// ───────────────────────── MTP speculation ─────────────────────────

const MTP_POPULARITY: &str = "glm52_nvfp4/vllm_mtp_k5/diverse_100/capture/20260922/popularity.json";

fn build_speculative(rank_count: u16, max_model_len: u32, draft_tokens: u32, mode: Glm52MtpMode, routing: Routing, bridge: &PerfApiBridge)
    -> UnisonGlm52TpModel {
    let (model, parallel) = (model_cfg(), parallel(rank_count, max_model_len));
    let demand = |layers, group_size| routing.demand(layers, group_size, rank_count);
    let body = demand(0..BODY_LAYERS, draft_tokens + 1);
    let mtp = MtpDeployment {
        draft_tokens,
        mode,
        first_demand: demand(BODY_LAYERS..BODY_LAYERS + 1, draft_tokens + 1),
        recurrent_demand: demand(BODY_LAYERS..BODY_LAYERS + 1, 1),
    };
    tensor_parallel::build_speculative("glm".to_string(), &model, &parallel, &body, &mtp, LayerFolding::AllIdentical, bridge).unwrap()
}

/// The sizes of the fork's TP4 server log: 145 graphs of whole 6-row requests with five MTP drafts, 144 of 8 rows with seven DFlash2 ones.
#[test]
fn verify_graphs_hold_whole_requests() {
    let base: Vec<u32> = [1, 2, 4].into_iter().chain((8..256).step_by(8)).chain((256..=2048).step_by(16)).collect();
    let with_largest = |largest| base.iter().copied().chain([largest]).collect::<Vec<_>>();
    assert_eq!([(1, 2048), (6, 2052), (8, 2048)].map(|(width, largest)| verify_capture_sizes(&with_largest(largest), width).len()), [147, 145, 144]);
    assert_eq!(verify_capture_sizes(&base, 6)[..4], [6, 12, 18, 24]);
}

/// A uniform decode step replays one graph, so all of attention runs the graph's rows. A draft pass and a step with prefill break the graph
/// inside attention: the search, the sparse attention and V-up run the step's own rows, the projections around them the graph's.
#[test]
fn attention_launches_the_rows_its_graph_replays() {
    let bridge = PerfApiBridge::structure_only().answering_misses();
    let build = |capture_sizes: &[u32]| {
        let (model, demand) = (model_cfg(), |layers, group_size| Routing::Uniform.demand(layers, group_size, 4));
        let parallel = Glm52VllmNvfp4DsaMoeParallel { cudagraph_capture_sizes: capture_sizes.to_vec(), ..parallel(4, 8_192) };
        let mtp = MtpDeployment { draft_tokens: 5, mode: Glm52MtpMode::FullIndex, first_demand: demand(75..76, 6), recurrent_demand: demand(75..76, 1) };
        tensor_parallel::build_speculative("glm".to_string(), &model, &parallel, &demand(0..75, 6), &mtp, LayerFolding::AllIdentical, &bridge).unwrap()
    };
    // Seven requests of six rows: 42 rows, and 7 rows in a recurrent draft pass.
    let batch = speculative_iteration(5, vec![speculative_group(&[], &[(3_000, 6); 7])]);
    let rows = |model: &UnisonGlm52TpModel| {
        let batch = model.speculative_batch(&batch).unwrap();
        let (_, recurrent) = batch.named_batches.iter().find(|(name, _)| *name == tensor_parallel::RECURRENT_DRAFT).unwrap();
        assert_eq!((batch.token_count, recurrent.token_count), (42, 7));
        (batch.padded_token_count, recurrent.padded_token_count)
    };
    assert_eq!(rows(&build(&[])), (42, 7));
    assert_eq!(rows(&build(&[8, 16, 32, 48, 64])), (48, 12));
    let model = build(&[8, 48, 64]);
    let launched_in = |batch: &SpeculativeArchInput, call: &str, field: &str| {
        let evaluated = evaluate_speculative(&model, model.forward.tree().clone(), batch);
        let mut rows: Vec<u64> = call_inputs(&evaluated, call, field).iter().map(|rows| rows.as_u64().unwrap()).collect();
        rows.sort_unstable();
        rows.dedup();
        rows
    };
    let launched = |call: &str, field: &str| launched_in(&batch, call, field);
    // The verify and the first draft pass, then the four recurrent ones.
    assert_eq!(launched("moe.router", "m"), [12, 48]);
    assert_eq!(launched("mtp.concat", "num_tokens"), [12, 48]);
    assert_eq!(launched("attention.o_proj", "m"), [12, 48]);
    assert_eq!(launched("indexer.q_proj", "m"), [12, 48]);
    // The target's 48 rows are eight requests; the draft passes score the seven real ones.
    assert_eq!(launched("indexer.decode_logits", "batch_size"), [7, 8]);
    // Seven rows of prefill and 30 of decode, in the graph of 48.
    let mixed = speculative_iteration(5, vec![speculative_group(&[(100, 7)], &[(3_000, 6); 5])]);
    assert_eq!(launched_in(&mixed, "attention.o_proj", "m"), [12, 48]);
    assert_eq!(launched_in(&mixed, "indexer.decode_logits", "batch_size"), [5, 6]);
}

/// One group's speculative input. decodes is (context, verify rows).
pub(crate) fn speculative_group(prefill_chunk_pairs: &[(u32, u32)], decodes: &[(u32, u32)]) -> SpeculativeArchGroupInput {
    let prefill_tokens: u32 = prefill_chunk_pairs.iter().map(|&(_, appended)| appended).sum();
    let decode_tokens: u32 = decodes.iter().map(|&(_, rows)| rows).sum();
    SpeculativeArchGroupInput {
        batch_tokens: prefill_tokens + decode_tokens,
        prefill_tokens,
        decode_tokens,
        prefill_chunk_pairs: prefill_chunk_pairs.to_vec(),
        decode_requests: decodes.iter().map(|&(kv_len, query_len)| SpeculativeDecodeInput { kv_len, query_len, committed_rows: 1 }).collect(),
        total_kv_len: prefill_chunk_pairs.iter().map(|&(prefix, appended)| prefix + appended).chain(decodes.iter().map(|&(context, _)| context)).sum(),
    }
}

pub(crate) fn speculative_iteration(draft_tokens: u32, groups: Vec<SpeculativeArchGroupInput>) -> SpeculativeArchInput {
    SpeculativeArchInput { draft_tokens, tokens_per_source_rank: groups.iter().map(|group| group.batch_tokens).collect(), groups, ..Default::default() }
}

pub(crate) fn evaluate_speculative(model: &dyn SpeculativeUnifiedModel, tree: kernel::CostTree, batch: &SpeculativeArchInput) -> Evaluated {
    assert_eq!(model.check_input(batch), Ok(()));
    Evaluated::new(tree, |slots, scratch, inputs| {
        inputs.clear();
        model.eval_speculative_iter_with_inputs(batch, slots, scratch, inputs)
    })
}

// ───────────────────────── Refused steps ─────────────────────────

#[test]
fn refuses_bad_steps() {
    let max_model_len = 8_192;
    let model = build_speculative(4, max_model_len, 5, Glm52MtpMode::FullIndex, Routing::Uniform, &PerfApiBridge::structure_only().answering_misses());
    let check = |input: &SpeculativeArchInput| SpeculativeUnifiedModel::check_input(&model, input);
    let good = speculative_group(&[(10, 5)], &[(100, 6)]);
    assert_eq!(check(&speculative_iteration(5, vec![good.clone()])), Ok(()));
    let refused = [
        speculative_iteration(4, vec![good.clone()]),
        speculative_iteration(5, vec![good.clone(), good.clone()]),
        speculative_iteration(5, vec![speculative_group(&[(3, 0)], &[])]),
        speculative_iteration(5, vec![speculative_group(&[(max_model_len, 1)], &[])]),
        speculative_iteration(5, vec![speculative_group(&[], &[(100, 3)])]),
        speculative_iteration(5, vec![speculative_group(&[], &[(max_model_len + 1, 6)])]),
        speculative_iteration(5, vec![SpeculativeArchGroupInput { batch_tokens: 9, ..good }]),
        // TP has one group, so no idle rank has to run along.
        speculative_iteration(5, vec![speculative_group(&[], &[])]),
    ];
    for (index, input) in refused.iter().enumerate() {
        assert!(check(input).is_err(), "refused {index}");
    }
}

// ───────────────────────── GLM-5.3 + DFlash2 ─────────────────────────

pub(crate) const DFLASH2_CORPUS: &str = "glm53_nvfp4/vllm_dflash2_k7/diverse_100/capture/20260922/manifest.json";

fn build_dflash2(rank_count: u16, max_model_len: u32, dflash2: &Dflash2Deployment, routing: Routing, bridge: &PerfApiBridge)
    -> UnisonGlm52TpModel {
    let (model, parallel) = (model_cfg(), parallel(rank_count, max_model_len));
    let demand = routing.demand(0..BODY_LAYERS, dflash2.draft_tokens + 1, rank_count);
    tensor_parallel::build_dflash2("glm".to_string(), &model, &parallel, &demand, dflash2, LayerFolding::AllIdentical, bridge).unwrap()
}

#[test]
#[ignore = "needs profile.db; run with --release"]
fn eval_time() {
    let bridge = PerfApiBridge::new().unwrap();
    let model = build_iterwise(4, 131_072, Routing::Popularity(POPULARITY_LONG), &bridge);
    for (batch_name, group) in timed_batches() {
        let batch = iteration(1, &[group]);
        println!("tp4 {batch_name}: {:.2} us", median_eval_us(&model, &batch));
    }
    let print = |name: &str, model: &dyn SpeculativeUnifiedModel, draft_tokens: u32| {
        let verifies = |count| contexts(count, 3_000).into_iter().map(|context| (context, draft_tokens + 1)).collect::<Vec<_>>();
        for (batch_name, group) in [("verify x32", speculative_group(&[], &verifies(32))), ("mixed", speculative_group(&[(2_000, 3_000), (0, 77)], &verifies(40)))] {
            let batch = speculative_iteration(draft_tokens, vec![group]);
            println!("{name} {batch_name}: {:.2} us", median_us(|slots, scratch| model.eval_speculative_iter(&batch, slots, scratch)));
        }
    };
    let model = build_speculative(4, 131_072, 5, Glm52MtpMode::FullIndex, Routing::Popularity(MTP_POPULARITY), &bridge);
    print("tp4 MTP k=5", &model, 5);
    let dflash2 = Dflash2Deployment { draft_tokens: 7, sliding_window: 2048, chain: Dflash2DraftChain::default() };
    let model = build_dflash2(4, 131_072, &dflash2, Routing::Corpus(DFLASH2_CORPUS), &bridge);
    print("tp4 dflash2", &model, 7);
}
