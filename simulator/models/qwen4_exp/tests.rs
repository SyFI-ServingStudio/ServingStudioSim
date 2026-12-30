//! What the model refuses, how it splits a step, and the kernel shapes and paths of the public deployment. The numbers are in
//! `tests/golden/arch/deployments/qwen4_exp_vllm_nvfp4_gdn_qsa_moe_speculative`.

use std::collections::BTreeSet;
use std::time::Instant;

use serde_json::{json, Value};

use super::*;
use contract::{SpeculativeArchGroupInput, SpeculativeArchInput, SpeculativeDecodeInput, SpeculativeUnifiedModel};
use crate::config::{PleTableResidency, Qwen4ExpCacheDtype, Qwen4ExpModelCfg};
use crate::config::{Qwen4ExpDemand, Qwen4ExpVllmParallel};
use kernel::expert_demand::ExpertDemand;
use kernel::routing::RoutingDistribution;
use kernel::{CostNode, CostTree, CoverageFlags, PerfApiBridge};
use language::batch::BatchStep;
use model_testing::test_support::{call_configs, call_inputs, call_ran, config_file, contexts, hub_file, missing_profile_rows, Evaluated};

const MAX_MODEL_LEN: u32 = 131_072;
/// The public preset's routing corpus.
const CORPUS: &str = "b4b749dc7f3fe4a8f2db45b76cfbabdba59515e0/qwen38_flash_next_nvfp4/vllm_mtp_k3/diverse_100/capture/20261013/manifest.json";

/// A deployment: the model, its options, and whether routing comes from the corpus or is uniform.
struct Deployment {
    name: &'static str,
    model: Qwen4ExpModelCfg,
    parallel: Qwen4ExpVllmParallel,
    uses_corpus: bool,
}

impl Deployment {
    /// The public preset.
    fn public() -> Self {
        Deployment {
            name: "公开部署",
            model: Qwen4ExpModelCfg::from_json(&config_file("qwen3_8_flash_next_nvfp4.json")).unwrap(),
            parallel: Qwen4ExpVllmParallel {
                max_model_len: MAX_MODEL_LEN,
                gpu_name: "NVIDIA B200".into(),
                cudagraph_capture_sizes: [1, 2, 4].into_iter().chain((8..=256).step_by(8)).chain((272..=2048).step_by(16)).collect(),
                draft_tokens: 3,
                kv_cache_dtype: Qwen4ExpCacheDtype::Fp8,
                indexer_kv_dtype: Qwen4ExpCacheDtype::Fp8,
                ple_table_residency: PleTableResidency::HostUva,
            },
            uses_corpus: true,
        }
    }

    fn variant(name: &'static str, change: impl FnOnce(&mut Deployment)) -> Self {
        let mut deployment = Deployment { name, ..Deployment::public() };
        change(&mut deployment);
        deployment
    }

    /// The target's 48 layers and the first MTP pass use the verify width; the later MTP passes use one row.
    fn demand(&self, uses_corpus: bool) -> Qwen4ExpDemand {
        let (layers, verify_width) = (self.model.num_layers() as usize, self.parallel.draft_tokens + 1);
        let demand = |layers: std::ops::Range<usize>, width: u32| if uses_corpus {
            ExpertDemand::corpus(&hub_file(CORPUS), width, layers).unwrap()
        } else {
            ExpertDemand::popularity(&RoutingDistribution::uniform(self.model.num_experts), 1)
        };
        Qwen4ExpDemand { body: demand(0..layers, verify_width), mtp: demand(layers..layers + 1, verify_width), mtp_recurrent: demand(layers..layers + 1, 1) }
    }

    fn build(&self, uses_corpus: bool, bridge: &PerfApiBridge) -> UnisonQwen4ExpModel {
        super::build("qwen4".into(), &self.model, &self.parallel, &self.demand(uses_corpus), bridge).unwrap()
    }

    fn verify_width(&self) -> u32 {
        self.parallel.draft_tokens + 1
    }

    /// Two deployments cannot be built on the real profile.db: a bf16 table looked up through host_uva (no
    /// backend), and verify above 8 rows, the fused verify kernel's limit: building its cache for a wider one panics in `sweep_grid`.
    fn can_be_priced(&self) -> bool {
        let table_is_priced = self.model.ple_table_dtype != DType::Bf16 || self.parallel.ple_table_residency == PleTableResidency::Device;
        self.verify_width() <= 8 && table_is_priced
    }
}

/// The public deployment, and one variant per option and structural branch.
fn deployments() -> Vec<Deployment> {
    vec![
        Deployment::public(),
        // Capture sizes of the other two chunk sizes in the alignment runs (presets/alignment/qwen38_flash_next_nvfp4_b200_tp1).
        Deployment::variant("chunk 4096", |deployment| deployment.parallel.cudagraph_capture_sizes.extend((2176..=4096).step_by(128))),
        Deployment::variant("chunk 8192", |deployment| deployment.parallel.cudagraph_capture_sizes.extend((2176..=8192).step_by(128))),
        Deployment::variant("uniform 路由", |deployment| deployment.uses_corpus = false),
        Deployment::variant("不用 CUDA graph", |deployment| deployment.parallel.cudagraph_capture_sizes.clear()),
        Deployment::variant("捕获尺寸不是 verify 宽度的倍数", |deployment| deployment.parallel.cudagraph_capture_sizes = vec![2048, 10, 2, 30, 10, 126]),
        Deployment::variant("draft 1", |deployment| deployment.parallel.draft_tokens = 1),
        Deployment::variant("draft 2", |deployment| deployment.parallel.draft_tokens = 2),
        Deployment::variant("draft 7，融合 verify 的上限", |deployment| deployment.parallel.draft_tokens = 7),
        Deployment::variant("draft 8，verify 不融合", |deployment| deployment.parallel.draft_tokens = 8),
        Deployment::variant("bf16 KV", |deployment| deployment.parallel.kv_cache_dtype = Qwen4ExpCacheDtype::Bf16),
        Deployment::variant("bf16 indexer KV", |deployment| deployment.parallel.indexer_kv_dtype = Qwen4ExpCacheDtype::Bf16),
        Deployment::variant("PLE 表在显存", |deployment| deployment.parallel.ple_table_residency = PleTableResidency::Device),
        Deployment::variant("max_model_len 32768", |deployment| deployment.parallel.max_model_len = 32_768),
        Deployment::variant("PLE 表 bf16，在显存", |deployment| {
            deployment.model.ple_table_dtype = DType::Bf16;
            deployment.parallel.ple_table_residency = PleTableResidency::Device;
        }),
        Deployment::variant("PLE 表 bf16，在内存", |deployment| deployment.model.ple_table_dtype = DType::Bf16),
        Deployment::variant("PLE 在第 0 层", |deployment| deployment.model.ple_layers = vec![0]),
        Deployment::variant("没有 PLE", |deployment| deployment.model.ple_layers.clear()),
    ]
}

// ───────────────────────── Batches ─────────────────────────

fn step(draft_tokens: u32, prefill_chunk_pairs: &[(u32, u32)], decode_requests: Vec<SpeculativeDecodeInput>) -> SpeculativeArchInput {
    let prefill_tokens: u32 = prefill_chunk_pairs.iter().map(|&(_, appended_tokens)| appended_tokens).sum();
    let decode_tokens: u32 = decode_requests.iter().map(|request| request.query_len).sum();
    SpeculativeArchInput {
        draft_tokens,
        groups: vec![SpeculativeArchGroupInput {
            batch_tokens: prefill_tokens + decode_tokens,
            prefill_tokens,
            decode_tokens,
            prefill_chunk_pairs: prefill_chunk_pairs.to_vec(),
            decode_requests,
            total_kv_len: 0,
        }],
        tokens_per_source_rank: Vec::new(),
        drafts_unused: false,
        dsa_cp: Vec::new(),
    }
}

/// One iteration per kind of batch. Request counts sit on both sides of each threshold at verify width 4; other widths stay valid.
fn batches(deployment: &Deployment) -> Vec<(&'static str, SpeculativeArchInput)> {
    let (draft_tokens, width, limit) = (deployment.parallel.draft_tokens, deployment.verify_width(), deployment.parallel.max_model_len);
    let verifies = |count: u32, first_context: u32| -> Vec<SpeculativeDecodeInput> {
        contexts(count, first_context).into_iter().enumerate()
            .map(|(index, kv_len)| SpeculativeDecodeInput { kv_len: kv_len.min(limit), query_len: width, committed_rows: 1 + index as u32 % width })
            .collect()
    };
    // A shortened verify always ends at max_model_len - 1; rows above the draft tokens become the draft tokens (still shortened).
    let clipped = |rows: u32| SpeculativeDecodeInput { kv_len: limit - 1, query_len: rows.min(draft_tokens), committed_rows: 1 };
    let with_clipped = |count: u32, clipped_rows: &[u32]| verifies(count, 3000).into_iter().chain(clipped_rows.iter().map(|&rows| clipped(rows))).collect::<Vec<_>>();
    let it = |prefills: &[(u32, u32)], decodes: Vec<SpeculativeDecodeInput>| step(draft_tokens, prefills, decodes);
    vec![
        ("decode 1 个请求", it(&[], verifies(1, 900))),
        ("decode 20 行补齐到 24", it(&[], verifies(5, 900))),
        ("decode 正好 24 行", it(&[], verifies(6, 900))),
        ("decode 64 行，16 个请求", it(&[], verifies(16, 5000))),
        ("decode 68 行", it(&[], verifies(17, 5000))),
        ("decode 60 行补齐到 64", it(&[], verifies(15, 60_000))),
        ("decode 上下文跨过选择预算 2048", it(&[], verifies(9, 1000))),
        ("decode 最短上下文", it(&[], verifies(3, width))),
        ("decode 256 行，共享专家并行上限", it(&[], verifies(64, 700))),
        ("decode 260 行补齐到 272", it(&[], verifies(65, 700))),
        ("decode 2048 行，最大捕获", it(&[], verifies(512, 700))),
        ("decode 2052 行，超过捕获", it(&[], verifies(513, 700))),
        ("prefill 1 行", it(&[(6000, 1)], vec![])),
        ("prefill 4 行", it(&[(0, 4)], vec![])),
        ("prefill 5 行，换发射表", it(&[(0, 5)], vec![])),
        ("prefill 333 行补齐", it(&[(0, 333)], vec![])),
        ("prefill 2048 行，最大捕获", it(&[(0, 2048)], vec![])),
        ("prefill 2049 行，超过捕获", it(&[(0, 2049)], vec![])),
        ("prefill 4000 行", it(&[(0, 4000)], vec![])),
        ("prefill 8192 行", it(&[(0, 8192)], vec![])),
        ("prefill 长前缀", it(&[(30_000, 2000)], vec![])),
        ("prefill 块跨过选择预算", it(&[(1500, 1000), (2040, 20)], vec![])),
        ("prefill 多块", it(&[(0, 300), (8192, 700), (512, 77), (20_000, 901)], vec![])),
        ("prefill 短 append", it(&[(6000, 1), (9000, 3), (40, 2)], vec![])),
        ("混合", it(&[(16_384, 1500), (0, 90)], verifies(24, 7000))),
        ("混合，decode 和 prefill 都不超过 64 行", it(&[(100, 30)], verifies(6, 7000))),
        ("混合，短 append", it(&[(4000, 1), (9000, 2)], verifies(4, 1500))),
        ("混合 256 行", it(&[(4000, 216)], verifies(10, 1500))),
        ("混合超过捕获", it(&[(0, 2000), (7, 300)], verifies(40, 900))),
        ("裁短，还带 draft", it(&[], vec![clipped(3)])),
        ("裁短，只剩一行", it(&[], vec![clipped(1)])),
        ("裁短的和满宽的一起", it(&[], with_clipped(7, &[2, 3]))),
        ("只剩一行的和满宽的一起", it(&[], with_clipped(7, &[1, 1]))),
        ("各种裁短", it(&[], with_clipped(20, &[1, 2, 3, 1]))),
        ("只有裁短，一行和多行都有", it(&[], with_clipped(0, &[1, 3, 2]))),
        ("prefill 和只剩一行的", it(&[(0, 700)], vec![clipped(1)])),
        ("prefill 和裁短的", it(&[(3000, 700), (0, 40)], with_clipped(0, &[2, 1]))),
        ("混合加裁短", it(&[(3000, 1500), (0, 40)], with_clipped(20, &[1, 2, 3]))),
    ]
}

// ───────────────────────── Structure and batch rules ─────────────────────────

/// Bad inputs are rejected with these reasons; every batch used here is accepted.
#[test]
fn check_input_gives_the_reason() {
    let bridge = PerfApiBridge::structure_only().answering_misses();
    let model = Deployment::public().build(false, &bridge);
    let decode = |kv_len, query_len| SpeculativeDecodeInput { kv_len, query_len, committed_rows: 1 };
    let good = step(3, &[(0, 5)], vec![decode(9, 4)]);
    let changed = |change: &dyn Fn(&mut SpeculativeArchInput)| {
        let mut input = good.clone();
        change(&mut input);
        input
    };
    let mut overflowing_context = step(3, &[(0, 5)], vec![]);
    overflowing_context.groups[0].prefill_chunk_pairs[0].0 = u32::MAX;
    let rejected = [
        (changed(&|input| input.draft_tokens = 2), "input draft_tokens 2 must match model draft_tokens 3"),
        (changed(&|input| input.groups.clear()), "expected exactly one attention group, got 0"),
        (changed(&|input| input.groups.push(input.groups[0].clone())), "expected exactly one attention group, got 2"),
        (changed(&|input| input.groups[0].prefill_tokens += 1), "prefill_tokens 6 must equal append sum 5"),
        (changed(&|input| input.groups[0].decode_tokens -= 1), "decode_tokens 3 must equal query_len sum 4"),
        (changed(&|input| input.groups[0].batch_tokens += 1), "batch_tokens 10 must equal prefill+decode 9"),
        (overflowing_context, "prefill request 0 context overflows u32"),
        (step(3, &[(7, 0)], vec![]), "prefill request 0 append must be nonzero"),
        (step(3, &[(MAX_MODEL_LEN, 1)], vec![]), "prefill request 0 context 131073 exceeds max_model_len 131072"),
        (step(3, &[], vec![decode(3, 4)]), "decode request 0: kv_len 3 must be in 4..=131072"),
        (step(3, &[], vec![decode(9, 0)]), "decode request 0: query_len 0 must be in 1..=4 (draft_tokens + 1)"),
        (step(3, &[], vec![decode(9, 5)]), "decode request 0: query_len 5 must be in 1..=4 (draft_tokens + 1)"),
        (step(3, &[], vec![decode(MAX_MODEL_LEN + 1, 4)]), "decode request 0: kv_len 131073 must be in 4..=131072"),
        // A shortened verify that is not at the context limit.
        (step(3, &[], vec![decode(900, 2)]), "decode request 0: a clipped verify row (2 of 4 queries) must end at max_model_len - 1 (131071), not kv_len 900"),
        (step(3, &[], vec![]), "an iteration must carry at least one token"),
    ];
    for (input, reason) in rejected {
        assert_eq!(model.check_input(&input).unwrap_err(), reason);
    }
    assert_eq!(model.check_input(&good), Ok(()));
    for deployment in deployments() {
        let model = deployment.build(false, &bridge);
        for (name, input) in batches(&deployment) {
            assert_eq!(model.check_input(&input), Ok(()), "{} {name}", deployment.name);
        }
    }
}

/// How QSA, GDN and the later MTP passes class shortened verify requests.
#[test]
fn clipped_verifies_are_classed_per_mixer() {
    let deployment = Deployment::public();
    let model = deployment.build(false, &PerfApiBridge::structure_only().answering_misses());
    let clipped = |query_len| SpeculativeDecodeInput { kv_len: MAX_MODEL_LEN - 1, query_len, committed_rows: 1 };
    let full = SpeculativeDecodeInput { kv_len: 5000, query_len: 4, committed_rows: 4 };
    let batch = model.batch_rules().iteration_batch(&step(3, &[(100, 50)], vec![full, clipped(3), clipped(1)])).unwrap();
    assert_eq!(batch.prefill_chunk_pairs, [(100, 50), (MAX_MODEL_LEN - 4, 3), (MAX_MODEL_LEN - 2, 1)]);
    assert_eq!((batch.decode_kv_lens(), batch.token_count, batch.padded_token_count, batch.replays_full_graph), (vec![5000], 58, 64, false));
    let gdn = batch.step(BatchStep::Named(super::batch::GDN));
    assert_eq!(gdn.prefill_chunk_pairs.iter().map(|&(_, appended_tokens)| appended_tokens).collect::<Vec<_>>(), [50, 1]);
    assert_eq!([super::batch::VERIFY_REQUESTS, super::batch::VERIFY_ROWS].map(|rows| gdn.resolve_row_count(rows)), [2, 7]);
    let endpoints = batch.step(BatchStep::Named(super::batch::ENDPOINTS));
    assert_eq!(endpoints.decode_kv_lens(), [152, 5002, MAX_MODEL_LEN, MAX_MODEL_LEN]);
    assert_eq!((endpoints.token_count, endpoints.request_count, endpoints.replays_full_graph), (4, 4, true));
}

/// The slots with `part` in their name, on the aux stream (under a `Parallel` node) and off it.
fn slots_by_stream(tree: &CostTree, part: &str) -> (BTreeSet<usize>, BTreeSet<usize>) {
    let (mut concurrent, mut serial) = (BTreeSet::new(), BTreeSet::new());
    let mut nodes = vec![(&tree.root, false)];
    while let Some((node, on_stream)) = nodes.pop() {
        match node {
            CostNode::Leaf(slot) => {
                if tree.slots[*slot].name.contains(part) {
                    if on_stream { &mut concurrent } else { &mut serial }.insert(*slot);
                }
            }
            CostNode::Parallel { children, .. } => nodes.extend(children.iter().map(|child| (child, true))),
            CostNode::Sum(children) | CostNode::Max { children, .. } => nodes.extend(children.iter().map(|child| (child, on_stream))),
            CostNode::Scale { child, .. } | CostNode::Labeled { child, .. } => nodes.push((child, on_stream)),
        }
    }
    (concurrent, serial)
}

/// The shared experts run beside the routed ones up to 256 rows and after them above. vLLM fork: envs.py:299
/// `VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD` = 256, compared with the padded rows in runner/shared_experts.py:104-116.
#[test]
fn shared_experts_leave_the_aux_stream_past_256_rows() {
    // Without captured graphs no step is padded.
    let deployment = Deployment::variant("no CUDA graph", |deployment| deployment.parallel.cudagraph_capture_sizes.clear());
    let model = deployment.build(false, &PerfApiBridge::structure_only().answering_misses());
    let tree = model.forward_program().tree().clone();
    let (concurrent, serial) = slots_by_stream(&tree, ".moe.shared.");
    assert!(!concurrent.is_empty() && concurrent.len() == serial.len(), "{concurrent:?} {serial:?}");
    for rows in [1, 256, 257, 8192] {
        let batch = step(3, &[(0, rows)], vec![]);
        let evaluated = Evaluated::new(tree.clone(), |slots, scratch, inputs| model.eval_speculative_iter_with_inputs(&batch, slots, scratch, inputs));
        let mut slots_at_all_rows = 0;
        for (on_stream, slots) in [(true, &concurrent), (false, &serial)] {
            for &slot in slots {
                // The later MTP passes run one row per request, whatever the target runs.
                let input = &evaluated.inputs[slot];
                let slot_rows = input.get("m").unwrap_or_else(|| &input["num_tokens"]).as_u64().unwrap();
                assert!(slot_rows == 1 || slot_rows == u64::from(rows), "{input}");
                slots_at_all_rows += usize::from(slot_rows == u64::from(rows));
                // On this bridge a kernel that ran is a flagged miss.
                let ran = evaluated.slots[slot].coverage.contains(CoverageFlags::NO_COVERAGE);
                assert_eq!(ran, on_stream == (slot_rows <= 256), "{} on_stream={on_stream} at {slot_rows} rows", tree.slots[slot].name);
            }
        }
        assert!(slots_at_all_rows > 0, "{rows} rows");
    }
}

/// vLLM 0.36.0 `overlap_ba_proj` (layers/mamba/gdn/qwen_gdn_linear_attn.py): the beta/gate projection overlaps the larger projection
/// only in a captured graph, and only up to 256 padded rows.
#[test]
fn beta_gate_projection_overlaps_only_in_small_captured_graphs() {
    for (has_graphs, rows, overlaps) in [(true, 4, true), (true, 256, true), (true, 257, false), (false, 4, false)] {
        let deployment = Deployment::variant("beta/gate overlap", |deployment| if !has_graphs { deployment.parallel.cudagraph_capture_sizes.clear() });
        let model = deployment.build(false, &PerfApiBridge::structure_only().answering_misses());
        let tree = model.forward_program().tree().clone();
        let (concurrent, serial) = slots_by_stream(&tree, "gdn.ba_proj");
        assert!(!concurrent.is_empty() && concurrent.len() == serial.len(), "{concurrent:?} {serial:?}");
        let evaluated = Evaluated::new(tree, |slots, scratch, inputs| model.eval_speculative_iter_with_inputs(&step(3, &[(0, rows)], vec![]), slots, scratch, inputs));
        let ran = |slot: &usize| evaluated.slots[*slot].coverage.contains(CoverageFlags::NO_COVERAGE);
        assert!(concurrent.iter().all(|slot| ran(slot) == overlaps) && serial.iter().all(|slot| ran(slot) != overlaps), "{rows} rows, graphs: {has_graphs}");
    }
}

/// Without a request that can use the drafts, vLLM v0.36.0 runs the first MTP pass alone, and its head only where a full graph holds it.
/// Every other call runs as before.
#[test]
fn unused_drafts_leave_the_first_draft_pass() {
    let model = Deployment::public().build(false, &PerfApiBridge::structure_only().answering_misses());
    let tree = model.forward_program().tree().clone();
    let verify = SpeculativeDecodeInput { kv_len: 5000, query_len: 4, committed_rows: 1 };
    let ran = |input: &SpeculativeArchInput| {
        let evaluated = Evaluated::new(tree.clone(), |slots, scratch, inputs| model.eval_speculative_iter_with_inputs(input, slots, scratch, inputs));
        // On this bridge a kernel that ran is a flagged miss.
        (0..tree.slots.len()).filter(|&slot| evaluated.slots[slot].coverage.contains(CoverageFlags::NO_COVERAGE)).collect::<BTreeSet<_>>()
    };
    for (prefills, decodes, replays_full_graph) in [(vec![(0, 2048)], vec![], false), (vec![(4096, 1152), (0, 896)], vec![], false), (vec![(0, 100)], vec![verify; 2], false), (vec![], vec![verify; 5], true)] {
        let used = step(3, &prefills, decodes);
        let unused = SpeculativeArchInput { drafts_unused: true, ..used.clone() };
        let (used, unused) = (ran(&used), ran(&unused));
        assert!(unused.is_subset(&used));
        let count = |slots: &BTreeSet<usize>, part: &str| slots.iter().filter(|&&slot| tree.slots[slot].name.contains(part)).count();
        // The first pass and the folded later ones.
        assert_eq!((count(&used, "mtp.head.lm_head"), count(&unused, "mtp.head.lm_head")), (2, usize::from(replays_full_graph)), "{prefills:?}");
        assert_eq!((count(&used, "mtp.embedding_proj"), count(&unused, "mtp.embedding_proj")), (2, 1), "{prefills:?}");
        for skipped in used.difference(&unused).map(|&slot| &tree.slots[slot].name) {
            assert!(skipped.contains("mtp.") || skipped.contains("prep.draft."), "{skipped}");
        }
    }
}

/// The kernel shapes the Qwen3.8-Flash-Next capture runs (they are the profiled rows).
#[test]
fn shapes_match_the_profiled_rows() {
    let model = Deployment::public().build(false, &PerfApiBridge::structure_only().answering_misses());
    let shapes = |call: &str, fields: &[&str]| call_configs(model.forward_program().tree(), call, fields);
    let sorted = |rows: Value| rows.as_array().unwrap().iter().map(Value::to_string).collect::<BTreeSet<_>>();
    // Hyper-connection mixers over four 2560-wide streams; the last one has no output gates.
    assert_eq!(shapes("attn_hc.down_silu", &["hidden_size", "hc_mult", "low_rank"]), json!([[2560, 4, 320]]));
    assert_eq!(shapes("mlp_hc.up_gate_mix", &["hidden_size", "hc_mult", "low_rank"]), json!([[2560, 4, 320]]));
    // Only the modules after an MoE block add the shared expert's gated output; the draft's first module follows the token embedding.
    assert_eq!(shapes("attn_hc.combine_norm", &["hidden_size", "gated_addend"]), json!([[2560, true], [2560, false]]));
    assert_eq!(shapes("mlp_hc.combine_norm", &["gated_addend"]), json!([[false]]));
    assert_eq!(shapes("final_mixer.combine_norm", &["gated_addend"]), json!([[true]]));
    assert_eq!(shapes("ple.combine", &["gated_addend"]), json!([[true]]));
    assert_eq!(shapes("final_mixer.down", &["n", "k"]), json!([[320, 10240]]));
    assert_eq!(shapes("hidden_repeat", &["output_bytes_per_token"]), json!([[20480]]));
    assert_eq!(shapes("head.lm_head", &["n", "k"]), json!([[248320, 2560]]));
    assert_eq!(shapes("moe.routed", &["routing_method"]), json!([["renormalize_naive"]]));

    // GDN: q and k 16 x 128, v and z 48 x 128; the state is 48 x 128 x 128.
    assert_eq!(shapes("gdn.qkvz_proj", &["n", "k", "dtype"]), json!([[16384, 2560, "bf16"]]));
    assert_eq!(shapes("gdn.ba_proj", &["n", "k"]), json!([[96, 2560]]));
    assert_eq!(shapes("gdn.out_proj", &["n", "k"]), json!([[2560, 6144]]));
    for (copy, elements) in [("verify_qkv_select", 10240), ("verify_beta_select", 48), ("verify_output_index_copy", 6144)] {
        assert_eq!(shapes(&format!("gdn.{copy}"), &["row_elements"]), json!([[elements]]), "{copy}");
    }
    assert_eq!(shapes("gdn.prefill.conv_prep", &["num_qk_heads", "num_value_heads", "head_dim"]), json!([[16, 48, 128]]));
    assert_eq!(shapes("gdn.prefill.chunk_delta_rule", &["num_key_heads", "num_heads"]), json!([[16, 48]]));
    assert_eq!(shapes("gdn.fused_verify.recurrent_norm", &["tokens_per_request"]), json!([[4]]));

    // QSA. The target verifies four rows per request; the later draft passes decode one.
    assert_eq!(shapes("qsa.qkv_index_proj", &["n", "k"]), json!([[13952, 2560]]));
    assert_eq!(shapes("qsa.o_proj", &["n", "k"]), json!([[2560, 6144]]));
    assert_eq!(shapes("qsa.prepare", &["ring_size", "kv_dtype", "index_dtype"]), json!([[8, "fp8_e4m3", "fp8_e4m3"]]));
    assert_eq!(shapes("qsa.indexer.topk_decode", &["logits_row_stride"]), json!([[32800]]));
    assert_eq!(shapes("qsa.attention.attn_decode", &["q_dtype"]), json!([["fp8_e4m3"]]));
    assert_eq!(sorted(shapes("qsa.indexer.logits_decode", &["next_n"])), sorted(json!([[4], [1]])));

    // PLE: 16 FP8 lookups 160 wide, a convolution over the 10240 stream channels.
    assert_eq!(shapes("ple.lookup", &["num_heads", "head_dim", "table_rows", "weight_dtype"]), json!([[16, 160, 320_001_536, "fp8_e4m3"]]));
    assert_eq!(shapes("ple.kv_proj", &["n", "k"]), json!([[12800, 2560]]));
    assert_eq!(shapes("ple.conv_spec", &["channels", "dilation"]), json!([[10240, 3]]));
    assert_eq!(shapes("ple.gate", &["hc_mult"]), json!([[4]]));
    assert_eq!(shapes("ple.finalize_copy", &["input_bytes_per_token"]), json!([[2560]]));
    assert_eq!(shapes("ple.dequant_cast", &["output_bytes_per_token"]), json!([[5120]]));
}

/// The launches of one layer's sparse attention, in the order vLLM v0.36.0 makes them (models/qwen4_exp/nvidia/qsa.py).
#[test]
fn qsa_launches_what_the_engine_does() {
    let model = Deployment::public().build(false, &PerfApiBridge::structure_only().answering_misses());
    let tree = model.forward_program().tree().clone();
    let verify = SpeculativeDecodeInput { kv_len: 5000, query_len: 4, committed_rows: 4 };
    let launches = |input: &SpeculativeArchInput| {
        let evaluated = Evaluated::new(tree.clone(), |slots, scratch, inputs| model.eval_speculative_iter_with_inputs(input, slots, scratch, inputs));
        let mut calls: Vec<(String, String)> = Vec::new();
        for (slot, metrics) in evaluated.tree.slots.iter().zip(&evaluated.slots) {
            // On this bridge a kernel that ran is a flagged miss.
            if let (Some((_, call)), true) = (slot.name.split_once(".qsa."), metrics.coverage.contains(CoverageFlags::NO_COVERAGE)) {
                let launch = (call.to_string(), slot.kind.to_string());
                if calls.contains(&launch) { break }
                calls.push(launch);
            }
        }
        calls
    };
    let list = |calls: &[(&str, &str)]| calls.iter().map(|&(call, kind)| (call.to_string(), kind.to_string())).collect::<Vec<_>>();
    let first = [("qkv_index_proj", "single_gemm"), ("prepare", "sparse_attention_prepare")];
    let decode = [("indexer.logits_decode", "sparse_indexer_logits_decode"), ("indexer.topk_decode", "sparse_indexer_topk")];
    let prefill = [("indexer.logits_prefill", "sparse_indexer_logits_prefill"), ("indexer.topk_prefill", "dsa_topk_prefill")];
    let (attend_decode, attend_prefill, last) = ([("attention.attn_decode", "sparse_gqa_paged_attention")], [("attention.attn_prefill", "block_sparse_gqa_prefill")], [("o_proj", "single_gemm")]);
    assert_eq!(launches(&step(3, &[], vec![verify; 5])), list(&[&first[..], &decode, &attend_decode, &last].concat()));
    assert_eq!(launches(&step(3, &[(0, 500)], vec![])), list(&[&first[..], &prefill, &attend_prefill, &last].concat()));
    assert_eq!(launches(&step(3, &[(0, 500)], vec![verify; 5])), list(&[&first[..], &decode, &prefill, &attend_decode, &attend_prefill, &last].concat()));
}

/// The prefill part of a GDN layer, as vLLM v0.36.0 launches it (layers/mamba/gdn/qwen_gdn_linear_attn.py): the output of a step with only
/// prefill stays where the delta rule wrote it, beside verify rows it is scattered.
#[test]
fn gdn_prefill_launches_what_the_engine_does() {
    let model = Deployment::public().build(false, &PerfApiBridge::structure_only().answering_misses());
    let verify = SpeculativeDecodeInput { kv_len: 5000, query_len: 4, committed_rows: 4 };
    let evaluate = |input: SpeculativeArchInput| Evaluated::new(model.forward_program().tree().clone(), |slots, scratch, inputs| model.eval_speculative_iter_with_inputs(&input, slots, scratch, inputs));
    let (alone, mixed) = (evaluate(step(3, &[(0, 500), (0, 100)], vec![])), evaluate(step(3, &[(0, 500), (0, 100)], vec![verify; 5])));
    for evaluated in [&alone, &mixed] {
        for call in ["prefill.conv_prep", "prefill.no_state_row", "prefill.state_row_select", "prefill.chunk_delta_rule", "gated_norm"] {
            assert!(call_ran(evaluated, &format!("gdn.{call}")), "{call}");
        }
        assert!(call_inputs(evaluated, "gdn.prefill.conv_prep", "num_sequences").iter().all(|sequences| sequences == 2));
        assert!(call_inputs(evaluated, "gdn.prefill.chunk_delta_rule", "max_sequence_length").iter().all(|length| length == 500));
        assert!(!call_ran(evaluated, "gdn.verify.beta_copy") && !call_ran(evaluated, "gdn.verify_output_copy"));
    }
    assert!(call_ran(&mixed, "gdn.prefill_output_index_copy") && !call_ran(&alone, "gdn.prefill_output_index_copy"));
}

/// 5 requests x 4 rows replay the 24-row graph: the fused kernel skips the padded rows, the attention launches over 24 / 4 requests.
#[test]
fn a_verify_only_step_takes_the_fused_kernel_at_the_real_requests() {
    let deployment = Deployment::public();
    let model = deployment.build(false, &PerfApiBridge::structure_only().answering_misses());
    let verify = SpeculativeDecodeInput { kv_len: 5000, query_len: 4, committed_rows: 4 };
    let input = step(3, &[], vec![verify; 5]);
    let batch = model.batch_rules().iteration_batch(&input).unwrap();
    assert_eq!((batch.token_count, batch.padded_token_count, batch.resolve_row_count(super::batch::LAUNCHED_DECODES)), (20, 24, 6));
    let gdn = batch.step(BatchStep::Named(super::batch::GDN));
    let rows = [super::batch::VERIFY_REQUESTS, super::batch::VERIFY_ROWS, super::batch::UNFUSED_VERIFY_REQUESTS, super::batch::PREFILL_REQUESTS];
    assert_eq!(rows.map(|rows| gdn.resolve_row_count(rows)), [5, 20, 0, 0]);
    let evaluated = Evaluated::new(model.forward_program().tree().clone(), |slots, scratch, inputs| model.eval_speculative_iter_with_inputs(&input, slots, scratch, inputs));
    assert!(call_inputs(&evaluated, "gdn.fused_verify.recurrent_norm", "batch_size").iter().all(|requests| requests == 5));
    assert!(call_ran(&evaluated, "gdn.fused_verify.recurrent_norm") && !call_ran(&evaluated, "gdn.verify.recurrent"));
}

/// vLLM's `_can_use_fused_gdn_mtp_decode`: at most 8 rows per request, and the value / key head ratios the kernel is compiled for.
#[test]
fn verify_past_the_fused_kernel_limits_takes_the_unfused_spec_path() {
    let deployment = Deployment::public();
    let supports = |value_heads: u32, verify_width: u32| {
        super::gdn::supports_fused_verify(&Qwen4ExpModelCfg { gdn_value_heads: value_heads, gdn_key_heads: 16, ..deployment.model.clone() }, verify_width)
    };
    assert_eq!([8, 9].map(|width| supports(48, width)), [true, false]);
    assert_eq!([1, 2, 3, 4, 6, 8].map(|ratio| supports(16 * ratio, 4)), [true, true, true, true, false, true]);
    let model = Deployment::variant("draft 8", |deployment| deployment.parallel.draft_tokens = 8).build(false, &PerfApiBridge::structure_only().answering_misses());
    let batch = model.batch_rules().iteration_batch(&step(8, &[], vec![SpeculativeDecodeInput { kv_len: 5000, query_len: 9, committed_rows: 1 }; 3])).unwrap();
    assert_eq!(batch.step(BatchStep::Named(super::batch::GDN)).resolve_row_count(super::batch::UNFUSED_VERIFY_REQUESTS), 3);
}

// ───────────────────────── With profile.db ─────────────────────────

fn missing_rows(deployment: &Deployment) -> Vec<String> {
    missing_profile_rows(|bridge| drop(deployment.build(deployment.uses_corpus, bridge)))
}

/// The profile rows each deployment misses: none for the public deployment.
#[test]
#[ignore = "needs profile.db, the Python perf_api and the corpus in the local HF cache"]
fn qwen4_exp_missing_profile_rows() {
    for deployment in deployments().iter().filter(|deployment| deployment.can_be_priced()) {
        println!("{} missing rows: {:?}", deployment.name, missing_rows(deployment));
    }
    assert!(missing_rows(&Deployment::public()).is_empty());
}

/// Median time of one evaluation (us), `before` and `after`.
#[test]
#[ignore = "timing; run with --release"]
fn qwen4_exp_eval_time() {
    fn median_us(mut evaluate: impl FnMut()) -> f64 {
        let mut samples: Vec<f64> = (0..4001).map(|_| {
            let start = Instant::now();
            evaluate();
            start.elapsed().as_secs_f64() * 1e6
        }).collect();
        samples.sort_by(f64::total_cmp);
        samples[samples.len() / 2]
    }
    let bridge = PerfApiBridge::new().unwrap();
    let deployment = Deployment::public();
    let model = deployment.build(true, &bridge);
    let timed = ["decode 64 行，16 个请求", "decode 2048 行，最大捕获", "prefill 2048 行，最大捕获", "混合", "混合加裁短"];
    for (name, batch) in batches(&deployment).iter().filter(|(name, _)| timed.contains(name)) {
        let (mut slots, mut scratch) = (Vec::new(), Vec::new());
        let eval_us = median_us(|| { std::hint::black_box(model.eval_speculative_iter(batch, &mut slots, &mut scratch)); });
        let batch_us = median_us(|| drop(std::hint::black_box(model.batch_rules().iteration_batch(batch).unwrap())));
        println!("{name}: slots {}  median {eval_us:.2} us (building the batch {batch_us:.2})", model.forward_program().n_slots());
    }
}
