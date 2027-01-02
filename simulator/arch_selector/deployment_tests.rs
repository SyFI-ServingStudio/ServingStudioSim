//! Every arch deployment a tracked preset uses (`tests/golden/arch/deployments.json`, written by `deployments.py` beside it), built
//! through the entries a run builds it with.
//!
//! One golden file and one test per arch type; the archs and options no preset uses follow the list. Each deployment is compared on the kernels it builds, on every answer of its contract,
//! on which batches it accepts and on what those batches run. Where profile.db lacks rows, the kernels and their Inputs are compared
//! without their times, and the golden file says so.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::models::test_support::{
    contexts, group, hub_file, iteration, iterwise_answers, missing_profile_rows, speculative_answers, tree_from, Evaluated,
};
use crate::models::golden::Golden;
use model_testing::layerwise::{compare_attention_side, compare_ffn_side};
use model_testing::limits::StepLimits;
use crate::arch_selector::build::{build_attn_model, build_ffn_model, build_iter_model, build_speculative_iter_model, builds_speculative_model};
use crate::arch_selector::config::{AttnArchSel, FfnArchSel, IterArchSel};
use contract::{
    ArchGroupInput, IterwiseUnifiedModel, SpeculativeArchGroupInput, SpeculativeArchInput, SpeculativeDecodeInput, SpeculativeUnifiedModel, UnifiedArchInput,
};
use kernel::PerfApiBridge;
use language::compile::trace::audit_launches;
use crate::arch_selector::programs;

#[derive(Deserialize)]
struct Listed {
    cudagraph_capture_sizes: BTreeMap<String, Vec<u32>>,
    deployments: BTreeMap<String, Deployment>,
}

#[derive(Deserialize)]
struct Deployment {
    gpu: String,
    arch: Map<String, Value>,
    /// Backend overrides by role, whose names start with the model's.
    backends: Option<HashMap<String, Vec<String>>>,
    /// What the workers of its presets admit.
    #[serde(default)]
    worker_limits: WorkerLimits,
    presets: Vec<String>,
    /// profile.db has no row of it yet, so it is compared without prices. The first capture must take the mark away.
    #[serde(skip)]
    no_rows_yet: bool,
}

/// The largest value any run gives its worker; `None` when a run sets none.
#[derive(Clone, Copy, Default, Deserialize)]
struct WorkerLimits {
    max_batch_tokens: Option<u32>,
    max_num_seqs: Option<u32>,
    pd_decode_rank_cap: Option<u32>,
}

fn listed() -> Listed {
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/arch/deployments.json");
    let mut listed: Listed = serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap();
    for deployment in listed.deployments.values_mut() {
        deployment.arch = opened(&deployment.arch, &listed.cudagraph_capture_sizes);
    }
    listed
}

/// The params with capture-size lists written out and files as this machine opens them.
fn opened(arch: &Map<String, Value>, capture_sizes: &BTreeMap<String, Vec<u32>>) -> Map<String, Value> {
    arch.iter().map(|(name, value)| match value.as_str() {
        Some(list) if name == "cudagraph_capture_sizes" => (name.clone(), capture_sizes[list].clone().into()),
        _ => (name.clone(), local_file(value)),
    }).collect()
}

/// `hf://datasets/<dataset>@<revision>/<path>` and repository-relative paths as this machine opens them.
fn local_file(value: &Value) -> Value {
    match value.as_str() {
        Some(file) if file.starts_with("hf://") => hub_file(file.split_once('@').unwrap().1).into(),
        Some(file) if file.starts_with("model/") || file.starts_with("presets/") => Path::new(env!("CARGO_MANIFEST_DIR")).join(file).to_str().unwrap().into(),
        _ => value.clone(),
    }
}

impl Deployment {
    fn tag(&self) -> &str {
        self.arch["type"].as_str().unwrap()
    }

    /// The selector a run parses: every param the list leaves out at its schema default.
    fn selector<Selector: serde::de::DeserializeOwned>(&self) -> Selector {
        let schema = crate::commands::list_params::list_params();
        let own = ["iter_wise", "layer_wise_attn", "layer_wise_ffn"].iter().find_map(|contract| schema["providers"]["arch"][*contract].get(self.tag())).unwrap();
        let mut arch = Map::new();
        for param in schema["arch_common"].as_array().unwrap().iter()
            .chain(own["params"].as_array().unwrap())
            .chain(own["worker_inputs"].as_array().into_iter().flatten())
        {
            if let Some(default) = param.get("default") {
                arch.insert(param["name"].as_str().unwrap().to_string(), default.clone());
            }
        }
        arch.extend(self.arch.clone());
        serde_json::from_value(Value::Object(arch)).unwrap()
    }

    /// The model name a deployment gives, which the backend overrides' role names start with.
    fn model_name(&self) -> String {
        self.backends.iter().flat_map(|backends| backends.keys()).next().map_or("unified", |role| role.split('.').next().unwrap()).to_string()
    }

    /// The capture this preset reads was never published: only its author's checkout has it.
    fn reads_an_unpublished_capture(&self) -> bool {
        self.arch.values().any(|value| value.as_str().is_some_and(|file| file.starts_with("logs/")))
    }
}

// ───────────────────────── batches ─────────────────────────

/// One decode; several; decodes past the smallest captured graphs; prefills only; both, with a rank that has little to do and one that has
/// nothing. Of each, what the deployment's `limits` admit.
fn batches(limits: &StepLimits) -> Vec<(&'static str, Vec<ArchGroupInput>)> {
    let wanted = [
        ("one decode", vec![group(&[], &contexts(1, 4000))]),
        ("decode", vec![group(&[], &contexts(8, 900))]),
        ("many decodes", vec![group(&[], &contexts(100, 2000)), group(&[], &contexts(37, 700))]),
        ("prefill", vec![group(&[(0, 1500), (3000, 500)], &[])]),
        ("mixed", vec![group(&[(3000, 700), (0, 300)], &contexts(6, 1200)), group(&[], &contexts(3, 5000)), group(&[], &[])]),
    ];
    wanted.into_iter().map(|(batch, ranks)| {
        let ranks: Vec<_> = ranks.iter().map(|rank| limits.fit(rank)).collect();
        limits.assert_admit(batch, &ranks);
        (batch, ranks)
    }).collect()
}

/// The step of a deployment with one attention group names no source ranks.
fn step(groups: u16, pattern: &[ArchGroupInput]) -> UnifiedArchInput {
    let mut batch = iteration(groups, pattern);
    if batch.groups.len() == 1 {
        batch.tokens_per_source_rank.clear();
    }
    batch
}

/// The same requests, each decode verifying `width` rows of which it accepts 1..=width.
fn speculative_step(groups: u16, pattern: &[ArchGroupInput], width: u32) -> SpeculativeArchInput {
    let groups: Vec<_> = iteration(groups, pattern).groups.into_iter().map(|group| {
        let decode_requests: Vec<_> = group.decode_kv_lens.iter().zip(0..).map(|(&kv_len, index)| SpeculativeDecodeInput { kv_len, query_len: width, committed_rows: 1 + index % width }).collect();
        let decode_tokens = decode_requests.len() as u32 * width;
        SpeculativeArchGroupInput {
            batch_tokens: group.prefill_tokens + decode_tokens,
            prefill_tokens: group.prefill_tokens,
            decode_tokens,
            prefill_chunk_pairs: group.prefill_chunk_pairs,
            decode_requests,
            total_kv_len: group.total_kv_len,
        }
    }).collect();
    SpeculativeArchInput { draft_tokens: width - 1, tokens_per_source_rank: groups.iter().map(|group| group.batch_tokens).collect(), groups, drafts_unused: false, dsa_cp: Vec::new() }
}

// ───────────────────────── one model ─────────────────────────

fn check_steps<Step>(golden: &mut Golden, name: &str, steps: &[(&str, Step)], accepts: impl Fn(&Step) -> bool) {
    golden.check_answer(&format!("{name} check_input"), steps.iter().map(|(batch, step)| (batch.to_string(), Value::Bool(accepts(step)))).collect::<Map<_, _>>());
}

fn check_iterwise(golden: &mut Golden, name: &str, model: &dyn IterwiseUnifiedModel, limits: &StepLimits) {
    golden.check_answer(name, iterwise_answers(model));
    golden.check_no_other_kernels(name, &tree_from(model.cost_log_manifest()));
    let steps: Vec<_> = batches(limits).into_iter().map(|(batch, groups)| (batch, step(model.num_attn_dp_groups(), &groups))).collect();
    check_steps(golden, name, &steps, |step| model.check_input(step).is_ok());
    for (batch, step) in steps.iter().filter(|(_, step)| model.check_input(step).is_ok()) {
        golden.check(&format!("{name} {batch}"), &Evaluated::iterwise(model, tree_from(model.cost_log_manifest()), step));
    }
}

fn check_speculative(golden: &mut Golden, name: &str, model: &dyn SpeculativeUnifiedModel, limits: &StepLimits, max_num_seqs: Option<u32>) {
    golden.check_answer(name, speculative_answers(model, max_num_seqs));
    golden.check_no_other_kernels(name, &tree_from(model.cost_log_manifest()));
    let steps: Vec<_> = batches(limits).into_iter().map(|(batch, groups)| (batch, speculative_step(model.num_attn_dp_groups(), &groups, limits.rows_per_decode))).collect();
    check_steps(golden, name, &steps, |step| model.check_input(step).is_ok());
    for (batch, step) in steps.iter().filter(|(_, step)| model.check_input(step).is_ok()) {
        let evaluated = Evaluated::new(tree_from(model.cost_log_manifest()), |slots, scratch, inputs| model.eval_speculative_iter_with_inputs(step, slots, scratch, inputs));
        golden.check(&format!("{name} {batch}"), &evaluated);
    }
}

/// What a pipeline deployment asks beyond the iter-wise contract (`deployment::pp`).
fn check_pipeline(golden: &mut Golden, name: &str, pipeline: &programs::UnisonPipeline, limits: &StepLimits) {
    let steps: Vec<_> = batches(limits).into_iter().map(|(batch, groups)| (batch, step(pipeline.stages[0].num_attn_dp_groups(), &groups))).collect();
    golden.check_answer(&format!("{name} pipeline"), json!({
        "kv_cache_layout": pipeline.kv_cache_layout,
        "kv_shares": format!("{:?}", pipeline.kv_shares),
        "activation_bytes_per_token": pipeline.activation_bytes_per_token,
        "stages": pipeline.stages.iter().map(|stage| iterwise_answers(&**stage)).collect::<Vec<_>>(),
        "send_bytes": pipeline.stages.iter().map(|stage| steps.iter().map(|(batch, step)| (batch.to_string(), json!(stage.pipeline_send_bytes(step)))).collect::<Map<_, _>>()).collect::<Vec<_>>(),
    }));
}

// ───────────────────────── one deployment ─────────────────────────

/// Builds an iter-wise deployment and gives everything it answers to the golden file. Without a golden file it only builds.
fn visit(name: &str, listed: &Deployment, bridge: &PerfApiBridge, golden: Option<&mut Golden>) {
    let selector: IterArchSel = listed.selector();
    let (gpu, model_name) = (&listed.gpu, listed.model_name());
    let _overrides = bridge.with_backend_overrides("main", listed.backends.as_ref());
    let budget = listed.worker_limits.max_batch_tokens;
    if builds_speculative_model(&selector) {
        let (model, draft_tokens) = build_speculative_iter_model(&selector, gpu, &model_name, bridge).unwrap_or_else(|error| panic!("{name}: {error:#}"));
        if let Some(golden) = golden {
            let cap = listed.worker_limits.max_num_seqs;
            let limit = cap.into_iter().chain(listed.worker_limits.pd_decode_rank_cap).min();
            check_speculative(golden, name, &*model, &StepLimits::speculative(&*model, draft_tokens, budget, limit), cap);
        }
        return;
    }
    let model = programs::iterwise(&selector, gpu, &model_name, bridge).unwrap_or_else(|error| panic!("{name}: {error:#}"));
    let Some(golden) = golden else { return };
    let limits = StepLimits { max_batch_tokens: budget, ..unbudgeted(selector.max_model_len().unwrap()) };
    check_iterwise(golden, name, &*model, &limits);
    if selector.is_pipeline() {
        check_pipeline(golden, name, &programs::pipeline(&selector, gpu, &model_name, bridge).unwrap(), &limits);
    }
}

/// A worker that runs whole prompts and one row a decode.
fn unbudgeted(max_model_len: u32) -> StepLimits {
    StepLimits { max_batch_tokens: None, max_requests: None, max_model_len, rows_per_decode: 1, drafting_slots: 0 }
}

/// Whether profile.db has every row the deployment reads, and a bridge to compare on.
fn bridge_for(golden: &mut Golden, name: &str, build: impl FnOnce(&PerfApiBridge)) -> PerfApiBridge {
    let priced = missing_profile_rows(build).is_empty();
    golden.check_answer(&format!("{name} priced"), priced);
    if priced { PerfApiBridge::new().unwrap() } else { PerfApiBridge::structure_only().answering_misses() }
}

/// What the golden files of some archs do not hold slot by slot.
fn open_golden(tag: &str, name: &str) -> Golden {
    let golden = Golden::open(name);
    if tag.starts_with("deepseek_v41_vllm") {
        golden.ignoring_idle_slots().summing(&["mega_moe"])
    } else if tag.starts_with("glm53_flash") {
        golden.ignoring_idle_slots()
    } else if tag.starts_with("kimi") {
        golden.ignoring_zero_row_inputs_of(&["gemm_fp32_output", "silu_and_mul", "single_gemm"])
    } else {
        golden
    }
}

/// Holds the launches every slot states to its price, in what `run` evaluates of `deployment` built with `bridge`.
fn audited(name: &str, deployment: &Deployment, bridge: &PerfApiBridge, run: impl FnOnce()) {
    let audit = audit_launches(bridge, run);
    println!("AUDIT {name}: compared {}, by rule {}, without data {}", audit.compared, audit.by_rule, audit.without_data);
    assert!(audit.mismatched.is_empty(), "{name}: the launches these slots state do not match their price: {:#?}", audit.mismatched);
    if deployment.no_rows_yet {
        // `compared` is not 0 here: the branch a step does not take costs 0, and that agrees.
        assert!(audit.without_data > 0, "{name}: it has rows now: remove its `no_rows_yet`");
    } else {
        assert!(audit.compared > 0, "{name}: no slot's launches were compared with its price");
    }
}

/// Holds a deployment to the golden file.
fn compare(golden: &mut Golden, name: &str, deployment: &Deployment) {
    match deployment.tag() {
        "qwen3_attn_tp" => {
            let build = |bridge: &PerfApiBridge| build_attn_model(&deployment.selector(), &deployment.gpu, "afd", bridge).unwrap();
            let bridge = bridge_for(golden, name, |bridge| drop(build(bridge)));
            let limits = unbudgeted(deployment.selector::<AttnArchSel>().max_model_len().unwrap());
            audited(name, deployment, &bridge, || compare_attention_side(golden, name, &*build(&bridge), &limits));
        }
        "qwen3_ffn_moe" | "qwen3_fp8_ffn_moe" => {
            let build = |bridge: &PerfApiBridge| build_ffn_model(&deployment.selector(), &deployment.gpu, "afd", bridge).unwrap();
            let bridge = bridge_for(golden, name, |bridge| drop(build(bridge)));
            audited(name, deployment, &bridge, || compare_ffn_side(golden, name, &*build(&bridge)));
        }
        _ => {
            let bridge = bridge_for(golden, name, |bridge| visit(name, deployment, bridge, None));
            audited(name, deployment, &bridge, || visit(name, deployment, &bridge, Some(golden)));
        }
    }
}

fn compare_type(tag: &str) {
    let mut golden = open_golden(tag, &format!("deployments/{tag}"));
    for (name, deployment) in listed().deployments.iter().filter(|(_, deployment)| deployment.tag() == tag) {
        if deployment.reads_an_unpublished_capture() {
            println!("note: {name}: not built, its capture is not published: {:?}", deployment.presets);
        } else {
            compare(&mut golden, name, deployment);
        }
    }
    golden.finish();
}

/// Archs no preset uses, with their GPU, model config and graph sizes that some batches fit and some do not. The Ergo one also runs the fused collectives, which no preset turns on.
fn unlisted() -> [Deployment; 6] {
    const B200: &str = "NVIDIA B200";
    let default_backends = |gpu: &str, model_config: &str, mut arch: Value| {
        arch["model_config"] = json!(model_config);
        let Value::Object(arch) = arch else { unreachable!() };
        Deployment { gpu: gpu.into(), arch, backends: None, worker_limits: WorkerLimits::default(), presets: Vec::new(), no_rows_yet: false }
    };
    // An APPROXIMATION, chosen for this test only: one GPU alone reads a table in its own process's anonymous memory. The arch's default is the
    // engine's own table in shared memory, `sglang_triton`, whose rows are not measured.
    let anonymous_engram_table = ["unified.verify.engram.lookup", "unified.prefill.engram.lookup"]
        .map(|role| (role.to_string(), vec!["sglang_triton_anonymous_table".to_string()]));
    [
        Deployment { backends: Some(HashMap::from(anonymous_engram_table)), ..default_backends("NVIDIA RTX PRO 6000 Blackwell Server Edition", "model/config/deepseek_v41_flash.json", json!({
            "type": "deepseek_v41_sglang_dspark", "fp8": true, "max_running_requests": 16, "chunked_prefill_size": 2048, "draft_tokens": 6, "engram_placement": "host_shared", "fabric": "pcie",
            "routing": "corpus", "token_corpus_file": "hf://datasets/UW-SyFI/servingstudio-workload@9c64b393b4d5769ffb88d5d74a1f67f6985dea4f/deepseek_v41_flash/vllm_dspark_k5/diverse_100/capture/20261106/manifest.json",
            "draft_routing": "popularity", "draft_expert_popularity_file": "model/expert_popularity/dsv41_dspark_draft_borrowed_target_layers_37_39.popularity.json" })) },
        default_backends(B200, "model/config/deepseek_v41_flash.json", json!({ "type": "deepseek_v41_vllm_pp", "fp8": true, "max_model_len": 131072, "routing": "uniform", "pp_size": 4, "max_num_batched_tokens": 2048, "max_num_seqs": 64, "cudagraph_capture_sizes": [8, 64, 256] })),
        default_backends(B200, "model/config/ergo_mxfp4.json", json!({ "type": "ergo_vllm_mxfp4_pp", "routing": "uniform", "prefill_cudagraph_capture_token_sizes": [512, 2048], "decode_cudagraph_capture_request_sizes": [8, 64] })),
        default_backends(B200, "model/config/ergo_mxfp4.json", json!({ "type": "ergo_vllm_mxfp4_tp_attn_ep_moe", "routing": "uniform", "prefill_cudagraph_capture_token_sizes": [512, 2048], "decode_cudagraph_capture_request_sizes": [8, 64], "fused_ag_min_rows": 0, "fused_rs_min_rows": 0 })),
        default_backends(B200, "model/config/hy41_flash_nvfp4.json", json!({ "type": "hy41_flash_sglang_nvfp4_dfly", "fp8": false, "routing": "uniform", "tp_size": 2, "draft_tokens": 7, "max_model_len": 131136, "max_running_requests": 128, "chunked_prefill_size": 8192 })),
        // The deployment profiling/README.md asks to measure first.
        Deployment { no_rows_yet: true, ..default_backends("AWS Trainium2 LNC2", "model/config/llama3_8b.json", json!({ "type": "llama3_vllm_neuron_tp", "fp8": false, "prefill_token_buckets": [512], "decode_request_buckets": [1, 2, 4, 8, 16, 32, 64, 128], "kv_blocks": 6782 })) },
    ]
}

#[test]
#[ignore = "needs profile.db, the Python perf_api and the presets' captures: just test-arch-golden deployment_tests"]
fn without_a_preset() {
    for mut deployment in unlisted() {
        deployment.arch = opened(&deployment.arch, &BTreeMap::new());
        let tag = deployment.tag();
        let mut golden = open_golden(tag, &format!("deployments/{tag}"));
        compare(&mut golden, tag, &deployment);
        golden.finish();
    }
}

/// Values the schema allows and the arch does not build, each on top of a deployment that builds.
#[test]
fn archs_refuse_options_they_do_not_model() {
    let listed = listed();
    let bridge = PerfApiBridge::structure_only().answering_misses();
    for (tag, param, value) in [
        ("qwen3_vllm_moe_dp_attn_ep_ffn", "attn_tp_size", json!(2)),
        ("qwen3_vllm_moe_dp_attn_ep_ffn", "hp_size", json!(2)),
        ("glm52_vllm_nvfp4_dsa_moe", "mtp_mode", json!("full_index")),
        ("glm52_vllm_nvfp4_dsa_moe", "mtp_mode", json!("index_share")),
        ("glm53_flash_vllm_nvfp4_dp_attn_ep_moe_dflash2", "layer_context_parallel", json!(true)),
        ("inkling_vllm_nvfp4_rel_attn_moe", "tp_size", json!(1)),
    ] {
        let preset = listed.deployments.values().find(|deployment| deployment.tag() == tag).unwrap();
        // Uniform routing reads no capture.
        let mut arch = preset.arch.clone();
        arch.retain(|name, _| !["expert_popularity_file", "token_corpus_file"].contains(&name.as_str()));
        arch.insert("routing".into(), json!("uniform"));
        let mut deployment = Deployment { gpu: preset.gpu.clone(), arch, backends: None, worker_limits: WorkerLimits::default(), presets: Vec::new(), no_rows_yet: false };
        let builds = |deployment: &Deployment| {
            let selector: IterArchSel = deployment.selector();
            if builds_speculative_model(&selector) {
                build_speculative_iter_model(&selector, &deployment.gpu, "unified", &bridge).is_ok()
            } else {
                build_iter_model(&selector, &deployment.gpu, "unified", &bridge).is_ok()
            }
        };
        assert!(builds(&deployment), "{tag}");
        deployment.arch.insert(param.into(), value.clone());
        assert!(!builds(&deployment), "{tag} {param}={value}");
    }
}

macro_rules! arch_types {
    ($($tag:ident)*) => {
        $(
            #[test]
            #[ignore = "needs profile.db, the Python perf_api and the presets' captures: just test-arch-golden deployment_tests"]
            fn $tag() {
                compare_type(stringify!($tag));
            }
        )*

        /// A preset with a new arch type needs a test here.
        #[test]
        fn every_listed_arch_type_has_a_test() {
            let tested = std::collections::BTreeSet::from([$(stringify!($tag)),*]);
            let listed = listed();
            assert_eq!(listed.deployments.values().map(Deployment::tag).collect::<std::collections::BTreeSet<_>>(), tested);
        }

        /// An arch without a preset needs a line in [`unlisted`].
        #[test]
        fn every_arch_type_has_a_test() {
            let unlisted = unlisted();
            let mut tested = std::collections::BTreeSet::from([$(stringify!($tag)),*]);
            tested.extend(unlisted.iter().map(Deployment::tag));
            let tags = IterArchSel::SCHEMA.iter().chain(AttnArchSel::SCHEMA).chain(FfnArchSel::SCHEMA).map(|(tag, _)| *tag);
            assert_eq!(tags.collect::<std::collections::BTreeSet<_>>(), tested);
        }
    };
}

arch_types! {
    deepseek_v41_vllm
    deepseek_v41_vllm_dp_attn_ep_moe
    deepseek_v41_vllm_dp_attn_ep_moe_dspark
    deepseek_v41_vllm_dspark
    deepseek_v41_vllm_serial_streams
    deepseek_v4_vllm
    deepseek_v4_vllm_serial_streams
    ergo_vllm_mxfp4_tp_attn_ep_moe_dspark
    glm52_sglang_nvfp4_tp_dsa_moe
    glm52_vllm_dsa_moe
    glm52_vllm_nvfp4_dp_attn_dsa_moe
    glm52_vllm_nvfp4_dsa_moe
    glm52_vllm_nvfp4_dsa_moe_speculative
    glm52_vllm_nvfp4_pp_dsa_moe
    glm53_flash_nvfp4_dp_attn_kda_tp_fused_ep_moe_dflash2
    glm53_flash_vllm_fp8_dp_attn_ep_moe
    glm53_flash_vllm_fp8_kda_dsa_moe
    glm53_flash_vllm_fp8_pp_kda_dsa_moe
    glm53_flash_vllm_nvfp4_dp_attn_ep_moe
    glm53_flash_vllm_nvfp4_dp_attn_ep_moe_dflash2
    glm53_flash_vllm_nvfp4_kda_dsa_moe
    glm53_flash_vllm_nvfp4_pp_kda_dsa_moe
    glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2
    glm53_vllm_nvfp4_dsa_moe_dflash2
    glm54_vllm_nvfp4_dp_attn_ep_moe
    glm54_vllm_nvfp4_dp_attn_ep_moe_dflash2
    inkling_vllm_nvfp4_rel_attn_moe
    kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark
    llama3_dense
    llama3_dense_tp
    llama3_dp_attn_tp_ffn
    mimo_v2_vllm_fp8_swa_moe
    minimax_m4_cp_prefill_ep_moe
    minimax_m4_dp_attn_ep_moe_dspark
    minimax_m4_official_dcp8
    minimax_m4_official_tp7_batch
    minimax_m4_owner_attn_ep_moe_dspark
    minimax_m4_pp
    minimax_m4_tp_attn_ep_moe_dspark
    qwen35_vllm_nvfp4_gdn_dense
    qwen36_local
    qwen3_attn_tp
    qwen3_ffn_moe
    qwen3_fp8_ffn_moe
    qwen3_moe_dp_attn_ep_ffn
    qwen3_moe_fp8_dp_attn_ep_ffn
    qwen3_vllm_moe_dp_attn_ep_ffn
    qwen4_exp_vllm_nvfp4_gdn_qsa_moe_speculative
}
