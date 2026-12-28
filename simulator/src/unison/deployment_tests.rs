//! Every arch deployment a tracked preset uses (`tests/golden/arch/deployments.json`, written by `deployments.py` beside it), built
//! through the entries a run builds it with: the hand-written arch with `unison: false`, the DSL program with `unison: true`.
//!
//! One golden file and one test per arch type. Each deployment is compared on the kernels it builds, on every answer of its contract,
//! on which batches it accepts and on what those batches run. Where profile.db lacks rows, the kernels and their Inputs are compared
//! without their times, and the golden file says so.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;

use serde::Deserialize;
use serde_json::{json, Map, Value};

use super::model::arch_comparison::{
    contexts, group, hub_file, iteration, iterwise_answers, missing_profile_rows, speculative_answers, tree_from, Evaluated,
};
use super::model::golden::Golden;
use super::model::qwen3_moe::tests::{compare_attention_side, compare_ffn_side};
use crate::arch::build;
use crate::arch_selector::build::{build_attn_model, build_ffn_model, build_iter_model, build_speculative_iter_model, builds_speculative_model};
use crate::arch_selector::config::IterArchSel;
use crate::contract::{
    ArchGroupInput, IterwiseUnifiedModel, SpeculativeArchGroupInput, SpeculativeArchInput, SpeculativeDecodeInput, SpeculativeUnifiedModel, UnifiedArchInput,
};
use crate::contract::kv_layout::{KvCacheLayout, PipelineKvShares};
use crate::timing::PerfApiBridge;
use crate::unison::deployment;

#[derive(Deserialize)]
struct Listed {
    cudagraph_capture_sizes: BTreeMap<String, Vec<u32>>,
    deployments: BTreeMap<String, Deployment>,
}

#[derive(Deserialize)]
struct Deployment {
    gpu: String,
    arch: Map<String, Value>,
    /// The worker's `max_batch_tokens`, for the archs that size buffers by it.
    step_tokens: Option<u32>,
    /// Backend overrides by role, whose names start with the model's. A role is a slot of the hand-written arch.
    backends: Option<HashMap<String, Vec<String>>>,
    /// The same overrides by the DSL program's slots.
    #[serde(skip)]
    dsl_backends: Option<HashMap<String, Vec<String>>>,
    presets: Vec<String>,
}

fn listed() -> Listed {
    let mut listed: Listed = golden_input("deployments.json");
    let mut dsl_backends: HashMap<String, HashMap<String, Vec<String>>> = golden_input("dsl_backends.json");
    for (name, deployment) in &mut listed.deployments {
        deployment.arch = opened(&deployment.arch, &listed.cudagraph_capture_sizes);
        deployment.dsl_backends = dsl_backends.remove(name);
        assert_eq!(deployment.backends.is_some(), deployment.dsl_backends.is_some(), "{name}: dsl_backends.json gives a preset's backend overrides under the DSL program's slot names");
    }
    assert!(dsl_backends.is_empty(), "dsl_backends.json: no such deployment: {:?}", dsl_backends.keys());
    listed
}

fn golden_input<Content: serde::de::DeserializeOwned>(file: &str) -> Content {
    serde_json::from_slice(&std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/arch").join(file)).unwrap()).unwrap()
}

/// `options.json`: options no preset uses, each on top of one deployment of its arch.
#[derive(Deserialize)]
struct ArchOptions {
    cudagraph_capture_sizes: BTreeMap<String, Vec<u32>>,
    archs: BTreeMap<String, Options>,
}

#[derive(Deserialize)]
struct Options {
    gpu: String,
    arch: Map<String, Value>,
    step_tokens: Option<u32>,
    options: Vec<ArchOption>,
}

#[derive(Deserialize)]
struct ArchOption {
    set: Map<String, Value>,
    /// `unison::deployment` has no program for it, and its error names this. Only the hand-written numbers are recorded.
    dsl_refuses: Option<String>,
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
    fn selector<Selector: serde::de::DeserializeOwned>(&self, unison: bool) -> Selector {
        let schema = crate::schema::list_params();
        let own = ["iter_wise", "layer_wise_attn", "layer_wise_ffn"].iter().find_map(|contract| schema["providers"]["arch"][*contract].get(self.tag())).unwrap();
        let mut arch = Map::new();
        for param in schema["arch_common"].as_array().unwrap().iter().chain(own["params"].as_array().unwrap()) {
            if let Some(default) = param.get("default") {
                arch.insert(param["name"].as_str().unwrap().to_string(), default.clone());
            }
        }
        arch.extend(self.arch.clone());
        arch.insert("unison".into(), unison.into());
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
/// nothing. Contexts stay below `longest`.
fn batches(longest: u32) -> Vec<(&'static str, Vec<ArchGroupInput>)> {
    let decodes = |count: u32, first: u32| contexts(count, first).into_iter().map(|context| context.min(longest - 1)).collect::<Vec<_>>();
    let prefix = 3000.min(longest / 2);
    vec![
        ("one decode", vec![group(&[], &decodes(1, 4000))]),
        ("decode", vec![group(&[], &decodes(8, 900))]),
        ("many decodes", vec![group(&[], &decodes(100, 2000)), group(&[], &decodes(37, 700))]),
        ("prefill", vec![group(&[(0, 1500), (prefix, 500)], &[])]),
        ("mixed", vec![group(&[(prefix, 700), (0, 300)], &decodes(6, 1200)), group(&[], &decodes(3, 5000)), group(&[], &[])]),
    ]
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
    SpeculativeArchInput { draft_tokens: width - 1, tokens_per_source_rank: groups.iter().map(|group| group.batch_tokens).collect(), groups, dsa_cp: Vec::new() }
}

// ───────────────────────── one model ─────────────────────────

/// Gives one side of a comparison to the golden file.
#[derive(Clone, Copy, PartialEq)]
enum Side {
    HandWritten,
    Dsl,
}

impl Side {
    fn answer(self, golden: &mut Golden, context: &str, answer: Value) {
        match self {
            Side::HandWritten => golden.original_answer(context, answer),
            Side::Dsl => golden.check_answer(context, answer),
        }
    }

    fn evaluation(self, golden: &mut Golden, context: &str, evaluated: &Evaluated) {
        match self {
            Side::HandWritten => golden.original(context, evaluated),
            Side::Dsl => golden.check(context, evaluated),
        }
    }

    /// Some hand-written archs also build slots no batch runs, so only a kernel of the DSL program's own is an error.
    fn kernels(self, golden: &mut Golden, context: &str, manifest: crate::timing::CostManifest) {
        match self {
            Side::HandWritten => golden.original_kernels(context, &tree_from(manifest)),
            Side::Dsl => golden.check_no_other_kernels(context, &tree_from(manifest)),
        }
    }

    fn iterwise(self, golden: &mut Golden, name: &str, model: &dyn IterwiseUnifiedModel, longest: u32) {
        self.answer(golden, name, iterwise_answers(model));
        self.kernels(golden, name, model.cost_log_manifest());
        let steps: Vec<_> = batches(longest).into_iter().map(|(batch, groups)| (batch, step(model.num_attn_dp_groups(), &groups))).collect();
        self.answer(golden, &format!("{name} check_input"), steps.iter().map(|(batch, step)| (batch.to_string(), Value::Bool(model.check_input(step).is_ok()))).collect::<Map<_, _>>().into());
        for (batch, step) in steps.iter().filter(|(_, step)| model.check_input(step).is_ok()) {
            self.evaluation(golden, &format!("{name} {batch}"), &Evaluated::iterwise(model, tree_from(model.cost_log_manifest()), step));
        }
    }

    fn speculative(self, golden: &mut Golden, name: &str, model: &dyn SpeculativeUnifiedModel, draft_tokens: u32) {
        self.answer(golden, name, speculative_answers(model));
        self.kernels(golden, name, model.cost_log_manifest());
        let steps: Vec<_> = batches(model.max_model_len()).into_iter().map(|(batch, groups)| (batch, speculative_step(model.num_attn_dp_groups(), &groups, draft_tokens + 1))).collect();
        self.answer(golden, &format!("{name} check_input"), steps.iter().map(|(batch, step)| (batch.to_string(), Value::Bool(model.check_input(step).is_ok()))).collect::<Map<_, _>>().into());
        for (batch, step) in steps.iter().filter(|(_, step)| model.check_input(step).is_ok()) {
            let evaluated = Evaluated::new(tree_from(model.cost_log_manifest()), |slots, scratch, inputs| model.eval_speculative_iter_with_inputs(step, slots, scratch, inputs));
            self.evaluation(golden, &format!("{name} {batch}"), &evaluated);
        }
    }

    fn pipeline(self, golden: &mut Golden, name: &str, pipeline: &PipelineFacts, longest: u32) {
        let steps: Vec<_> = batches(longest).into_iter().map(|(batch, groups)| (batch, step(pipeline.stages[0].num_attn_dp_groups(), &groups))).collect();
        self.answer(golden, &format!("{name} pipeline"), json!({
            "kv_cache_layout": pipeline.kv_cache_layout,
            "kv_shares": format!("{:?}", pipeline.kv_shares),
            // The original counts an Ergo row crossing a stage as 4 bytes per hidden value, and at one stage too. The DSL program
            // corrects it on purpose, and `model::ergo::tests` holds that number.
            "activation_bytes_per_token": (!name.starts_with("ergo")).then_some(pipeline.activation_bytes_per_token),
            "stages": pipeline.stages.iter().map(|stage| iterwise_answers(&**stage)).collect::<Vec<_>>(),
            "send_bytes": pipeline.stages.iter().map(|stage| steps.iter().map(|(batch, step)| (batch.to_string(), json!(stage.pipeline_send_bytes(step)))).collect::<Map<_, _>>()).collect::<Vec<_>>(),
        }));
    }
}

/// What a pipeline deployment asks beyond the iter-wise contract (`deployment::pp`).
struct PipelineFacts {
    stages: Vec<Arc<dyn IterwiseUnifiedModel>>,
    kv_cache_layout: KvCacheLayout,
    kv_shares: PipelineKvShares,
    activation_bytes_per_token: u64,
}

fn hand_written_pipeline(selector: &IterArchSel, gpu: &str, name: &str, bridge: &PerfApiBridge) -> Option<PipelineFacts> {
    macro_rules! facts {
        ($pipeline:expr) => {{
            let pipeline = $pipeline.unwrap();
            PipelineFacts {
                stages: pipeline.stages().iter().map(|stage| stage.clone() as Arc<dyn IterwiseUnifiedModel>).collect(),
                kv_cache_layout: pipeline.pipeline_kv_cache_layout(),
                kv_shares: pipeline.pipeline_kv_shares(),
                activation_bytes_per_token: pipeline.activation_bytes_per_token(),
            }
        }};
    }
    Some(match selector {
        IterArchSel::MinimaxM4Pp { .. } => facts!(build::minimax_m4_pp(selector, gpu, name, bridge)),
        IterArchSel::ErgoVllmMxfp4Pp { .. } => facts!(build::ergo_vllm_mxfp4_pp(selector, gpu, name, bridge)),
        IterArchSel::Glm52VllmNvfp4PpDsaMoe { .. } => facts!(build::glm52_vllm_nvfp4_pp_dsa_moe(selector, gpu, name, bridge)),
        IterArchSel::Glm53FlashVllmFp8PpKdaDsaMoe { .. } | IterArchSel::Glm53FlashVllmNvfp4PpKdaDsaMoe { .. } => facts!(build::glm53_flash_vllm_fp8_pp_kda_dsa_moe(selector, gpu, name, bridge)),
        IterArchSel::DeepseekV41VllmPp { .. } => facts!(build::deepseek_v41_vllm_pp(selector, gpu, name, bridge)),
        _ => return None,
    })
}

fn dsl_pipeline(selector: &IterArchSel, gpu: &str, name: &str, bridge: &PerfApiBridge) -> PipelineFacts {
    let pipeline = deployment::pipeline(selector, gpu, name, bridge).unwrap();
    PipelineFacts {
        stages: pipeline.stages,
        kv_cache_layout: pipeline.kv_cache_layout,
        kv_shares: pipeline.kv_shares,
        activation_bytes_per_token: pipeline.activation_bytes_per_token,
    }
}

// ───────────────────────── one deployment ─────────────────────────

/// Builds one side of an iter-wise deployment and gives everything it answers to the golden file. Without a golden file it only builds.
fn visit(side: Side, name: &str, listed: &Deployment, bridge: &PerfApiBridge, golden: Option<&mut Golden>) {
    let selector: IterArchSel = listed.selector(side == Side::Dsl);
    let (gpu, model_name) = (&listed.gpu, listed.model_name());
    let _overrides = bridge.with_backend_overrides("main", if side == Side::Dsl { listed.dsl_backends.as_ref() } else { listed.backends.as_ref() });
    if builds_speculative_model(&selector) {
        let (model, draft_tokens) = build_speculative_iter_model(&selector, gpu, &model_name, bridge).unwrap_or_else(|error| panic!("{name}: {error:#}"));
        if let Some(golden) = golden {
            side.speculative(golden, name, &*model, draft_tokens);
        }
        return;
    }
    let model: Box<dyn IterwiseUnifiedModel> = match (listed.step_tokens, side) {
        (Some(_), Side::HandWritten) => Box::new(build::deepseek_v4_vllm(&selector, listed.step_tokens, gpu, &model_name, bridge).unwrap()),
        (Some(_), Side::Dsl) => Box::new(deployment::iterwise(&selector, listed.step_tokens, gpu, &model_name, bridge).unwrap()),
        (None, _) => build_iter_model(&selector, gpu, &model_name, bridge).unwrap_or_else(|error| panic!("{name}: {error:#}")),
    };
    let Some(golden) = golden else { return };
    let longest = selector.max_model_len().unwrap();
    side.iterwise(golden, name, &*model, longest);
    let facts = match side {
        Side::HandWritten => hand_written_pipeline(&selector, gpu, &model_name, bridge),
        Side::Dsl => is_pipeline(&selector).then(|| dsl_pipeline(&selector, gpu, &model_name, bridge)),
    };
    if let Some(facts) = facts {
        side.pipeline(golden, name, &facts, longest);
    }
}

fn is_pipeline(selector: &IterArchSel) -> bool {
    matches!(selector, IterArchSel::MinimaxM4Pp { .. } | IterArchSel::ErgoVllmMxfp4Pp { .. } | IterArchSel::Glm52VllmNvfp4PpDsaMoe { .. } | IterArchSel::DeepseekV41VllmPp { .. }
        | IterArchSel::Glm53FlashVllmFp8PpKdaDsaMoe { .. } | IterArchSel::Glm53FlashVllmNvfp4PpKdaDsaMoe { .. })
}

/// The rows profile.db lacks for one side, and a bridge to compare on.
fn bridge_for(golden: &mut Golden, name: &str, with_dsl: bool, build: impl Fn(Side, &PerfApiBridge)) -> PerfApiBridge {
    let priced = |side| missing_profile_rows(|bridge| build(side, bridge)).is_empty();
    let hand_written = priced(Side::HandWritten);
    Side::HandWritten.answer(golden, &format!("{name} priced"), hand_written.into());
    if with_dsl {
        Side::Dsl.answer(golden, &format!("{name} priced"), priced(Side::Dsl).into());
    }
    if hand_written { PerfApiBridge::new().unwrap() } else { PerfApiBridge::structure_only() }
}

/// The exceptions of `model/`'s own comparisons: where a branch did not run, some originals write a placeholder Input. Every other
/// arch is compared on those Inputs too.
fn open_golden(tag: &str, name: &str) -> Golden {
    let golden = Golden::open(name);
    if tag.starts_with("deepseek_v41_vllm") {
        // The original also prices the layers of a mega MoE kind as one averaged slot.
        golden.ignoring_idle_slots().summing(&["mega_moe"])
    } else if tag.starts_with("glm53_flash") {
        golden.ignoring_idle_slots()
    } else if tag.starts_with("kimi") {
        golden.ignoring_zero_row_inputs_of(&["gemm_fp32_output", "silu_and_mul", "single_gemm"])
    } else {
        golden
    }
}

/// Holds the hand-written arch, and the DSL program when `with_dsl`, to the golden file.
fn compare(golden: &mut Golden, name: &str, deployment: &Deployment, with_dsl: bool) {
    match deployment.tag() {
        "qwen3_attn_tp" => {
            let build = |side, bridge: &PerfApiBridge| build_attn_model(&deployment.selector(side == Side::Dsl), &deployment.gpu, "afd", bridge).unwrap();
            let bridge = bridge_for(golden, name, true, |side, bridge| drop(build(side, bridge)));
            compare_attention_side(golden, name, [&*build(Side::HandWritten, &bridge), &*build(Side::Dsl, &bridge)]);
        }
        "qwen3_ffn_moe" | "qwen3_fp8_ffn_moe" => {
            let build = |side, bridge: &PerfApiBridge| build_ffn_model(&deployment.selector(side == Side::Dsl), &deployment.gpu, "afd", bridge).unwrap();
            let bridge = bridge_for(golden, name, true, |side, bridge| drop(build(side, bridge)));
            compare_ffn_side(golden, name, [&*build(Side::HandWritten, &bridge), &*build(Side::Dsl, &bridge)]);
        }
        _ => {
            let bridge = bridge_for(golden, name, with_dsl, |side, bridge| visit(side, name, deployment, bridge, None));
            visit(Side::HandWritten, name, deployment, &bridge, Some(golden));
            if with_dsl {
                visit(Side::Dsl, name, deployment, &bridge, Some(golden));
            }
        }
    }
}

fn compare_type(tag: &str) {
    let mut golden = open_golden(tag, &format!("deployments/{tag}"));
    for (name, deployment) in listed().deployments.iter().filter(|(_, deployment)| deployment.tag() == tag) {
        if deployment.reads_an_unpublished_capture() {
            println!("note: {name}: not built, its capture is not published: {:?}", deployment.presets);
        } else {
            compare(&mut golden, name, deployment, true);
        }
    }
    golden.finish();
}

fn compare_options(tag: &str) {
    let ArchOptions { cudagraph_capture_sizes, mut archs } = golden_input("options.json");
    let Options { gpu, arch, step_tokens, options } = archs.remove(tag).unwrap();
    let mut golden = open_golden(tag, &format!("options/{tag}"));
    for option in options {
        let mut params = arch.clone();
        params.extend(option.set.clone());
        if params.get("routing") == Some(&json!("random")) {
            params.remove("expert_popularity_file");
        }
        let deployment = Deployment { gpu: gpu.clone(), arch: opened(&params, &cudagraph_capture_sizes), step_tokens, backends: None, dsl_backends: None, presets: Vec::new() };
        let name = format!("{tag}: {}", Value::Object(option.set));
        let [hand_written, dsl] = [false, true].map(|unison| build_error(&deployment, unison));
        golden.original_answer(&format!("{name} builds"), hand_written.is_none());
        if let Some(error) = &hand_written {
            println!("note: {name}: the hand-written arch refuses it: {error}");
        }
        match option.dsl_refuses {
            Some(reason) => {
                let error = dsl.as_ref().unwrap_or_else(|| panic!("{name}: the DSL program has it now: remove dsl_refuses in options.json to compare it"));
                assert!(error.contains(&reason), "{name}: {error}");
                println!("note: {name}: only the hand-written arch is compared, the DSL program refuses it");
            }
            None => {
                golden.check_answer(&format!("{name} builds"), dsl.is_none());
                assert!(dsl.is_none() || hand_written.is_some(), "{name}: only the DSL program refuses it: {dsl:?}");
            }
        }
        if hand_written.is_none() {
            compare(&mut golden, &name, &deployment, dsl.is_none());
        }
    }
    golden.finish();
}

/// Why a deployment cannot be built, prices aside.
fn build_error(deployment: &Deployment, unison: bool) -> Option<String> {
    let (bridge, gpu) = (PerfApiBridge::structure_only(), &deployment.gpu);
    let error = match deployment.tag() {
        "qwen3_attn_tp" => build_attn_model(&deployment.selector(unison), gpu, "afd", &bridge).err(),
        "qwen3_ffn_moe" | "qwen3_fp8_ffn_moe" => build_ffn_model(&deployment.selector(unison), gpu, "afd", &bridge).err(),
        _ => {
            let selector: IterArchSel = deployment.selector(unison);
            if builds_speculative_model(&selector) { build_speculative_iter_model(&selector, gpu, "unified", &bridge).err() } else { build_iter_model(&selector, gpu, "unified", &bridge).err() }
        }
    };
    error.map(|error| format!("{error:#}"))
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

macro_rules! options {
    ($($tag:ident)*) => {
        mod options {
            $(
                #[test]
                #[ignore = "needs profile.db, the Python perf_api and the presets' captures: just test-arch-golden deployment_tests"]
                fn $tag() {
                    super::compare_options(stringify!($tag));
                }
            )*

            #[test]
            fn every_listed_arch_type_has_a_test() {
                let tested = std::collections::BTreeSet::from([$(stringify!($tag)),*]);
                assert_eq!(super::golden_input::<super::ArchOptions>("options.json").archs.keys().map(String::as_str).collect::<std::collections::BTreeSet<_>>(), tested);
            }
        }
    };
}

options! {
    deepseek_v41_vllm
    deepseek_v41_vllm_dp_attn_ep_moe
    deepseek_v41_vllm_dp_attn_ep_moe_dspark
    deepseek_v41_vllm_dspark
    deepseek_v41_vllm_pp
    deepseek_v41_vllm_serial_streams
    deepseek_v4_vllm
    deepseek_v4_vllm_serial_streams
    ergo_vllm_mxfp4_pp
    ergo_vllm_mxfp4_tp_attn_ep_moe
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
    qwen3_ffn_moe
    qwen3_fp8_ffn_moe
    qwen3_moe_dp_attn_ep_ffn
    qwen3_moe_fp8_dp_attn_ep_ffn
    qwen3_vllm_moe_dp_attn_ep_ffn
    qwen4_exp_vllm_nvfp4_gdn_qsa_moe_speculative
}

// ───────────────────────── MiniMax-M4 with HiSparse ─────────────────────────

const MINIMAX_M4_POPULARITY: &str = "model/expert_popularity/minimax_m4_borrowed_dsv41flash_dspark_k5.popularity.json";

/// No preset turns it on. M4 has no measured miss curve; the GLM-5.3 one stands in.
#[test]
#[ignore = "needs profile.db, the Python perf_api and the presets' captures: just test-arch-golden deployment_tests"]
fn minimax_m4_hisparse() {
    let mut golden = Golden::open("deployments/minimax_m4_hisparse");
    for (tag, draft_tokens) in ["minimax_m4_tp_attn_ep_moe_dspark", "minimax_m4_dp_attn_ep_moe_dspark", "minimax_m4_owner_attn_ep_moe_dspark"].into_iter().flat_map(|tag| [(tag, 7), (tag, 0)]) {
        let mut deployment = Deployment { gpu: "NVIDIA B300".into(), arch: Map::new(), step_tokens: None, backends: None, dsl_backends: None, presets: Vec::new() };
        for (param, value) in [("type", json!(tag)), ("model_config", local_file(&json!("model/config/minimax_m4.json"))), ("fp8", json!(true)), ("draft_tokens", json!(draft_tokens)), ("routing", json!("popularity")),
            ("expert_popularity_file", local_file(&json!(MINIMAX_M4_POPULARITY)))] {
            deployment.arch.insert(param.into(), value);
        }
        for (prefill, exposed_io_fraction) in [("none", 1.0), ("load_once", 0.5)] {
            for (param, value) in [("hisparse_buffer_tokens", json!(65536)), ("hisparse_gpus_per_node", json!(8)), ("hisparse_h2d_gb_per_s", json!(50.0)), ("hisparse_prefill", json!(prefill)),
                ("hisparse_exposed_io_fraction", json!(exposed_io_fraction)), ("hisparse_miss_table", local_file(&json!("model/hisparse/glm53_swe_rebench_lru_warm.json")))] {
                deployment.arch.insert(param.into(), value);
            }
            let name = format!("{tag} k={draft_tokens} prefill={prefill} exposed={exposed_io_fraction}");
            compare(&mut golden, &name, &deployment, true);
        }
    }
    golden.finish();
}
