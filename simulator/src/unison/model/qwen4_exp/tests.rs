//! 对照原 arch：每个 kernel 的 kind、config、次数、Input 和逐位结果都相同（没执行的 slot 记的 Input 也相同），整迭代总量用 f64 比。
//! 对照的规则见 `arch_comparison`。

use std::collections::BTreeSet;
use std::time::Instant;

use super::*;
use crate::contract::{SpeculativeArchGroupInput, SpeculativeArchInput, SpeculativeDecodeInput, SpeculativeUnifiedModel};
use crate::unison::model::qwen4_exp::config::{PleTableResidency, Qwen4ExpCacheDtype, Qwen4ExpModelCfg};
use crate::arch::qwen4_exp_vllm_nvfp4_gdn_qsa_moe as original;
use crate::unison::model::qwen4_exp::config::{Qwen4ExpDemand, Qwen4ExpVllmParallel};
use crate::arch::qwen4_exp_vllm_nvfp4_gdn_qsa_moe::Qwen4ExpVllmSpeculativeModel;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::routing::RoutingDistribution;
use crate::timing::{CoverageFlags, PerfApiBridge};
use crate::unison::batch::BatchStep;
use crate::unison::model::arch_comparison::{accepted, config_file, contexts, hub_file, missing_profile_rows, speculative_answers, Evaluated};
use crate::unison::model::golden::Golden;

const MAX_MODEL_LEN: u32 = 131_072;
/// 公开 preset 的路由 corpus。
const CORPUS: &str = "b4b749dc7f3fe4a8f2db45b76cfbabdba59515e0/qwen38_flash_next_nvfp4/vllm_mtp_k3/diverse_100/capture/20261013/manifest.json";

/// 一个部署：模型、旋钮，和路由用 corpus 还是 uniform。
struct Deployment {
    name: &'static str,
    model: Qwen4ExpModelCfg,
    parallel: Qwen4ExpVllmParallel,
    uses_corpus: bool,
}

impl Deployment {
    /// 公开 preset。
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

    /// 按原 arch 的 `ExpertDemandSource`：目标模型的 48 层和 MTP 第一遍用 verify 宽度，MTP 之后各遍用一行。
    fn demand(&self, uses_corpus: bool) -> Qwen4ExpDemand {
        let (layers, verify_width) = (self.model.num_layers() as usize, self.parallel.draft_tokens + 1);
        let demand = |layers: std::ops::Range<usize>, width: u32| if uses_corpus {
            ExpertDemand::corpus(&hub_file(CORPUS), width, layers).unwrap()
        } else {
            ExpertDemand::popularity(&RoutingDistribution::uniform(self.model.num_experts), 1)
        };
        Qwen4ExpDemand { body: demand(0..layers, verify_width), mtp: demand(layers..layers + 1, verify_width), mtp_recurrent: demand(layers..layers + 1, 1) }
    }

    fn build_original(&self, uses_corpus: bool, bridge: &PerfApiBridge) -> Qwen4ExpVllmSpeculativeModel {
        let configs = original::build_configs(&self.model, &self.parallel, self.demand(uses_corpus)).unwrap();
        original::build("qwen4".into(), original::resolve_configs(&configs), bridge).unwrap()
    }

    fn build_unison(&self, uses_corpus: bool, bridge: &PerfApiBridge) -> UnisonQwen4ExpModel {
        build("qwen4".into(), &self.model, &self.parallel, &self.demand(uses_corpus), bridge).unwrap()
    }

    fn verify_width(&self) -> u32 {
        self.parallel.draft_tokens + 1
    }

    /// 两种部署原 arch 接真的 profile 库时也建不出，只能不查库地比：host_uva 查 bf16 表（没有 backend），和 verify 超过 8 行。
    /// 融合 verify 的 kernel 最多 8 行，原 arch 不管用不用都会给它建 cache，更宽的在它的 `sweep_grid` 里 panic。
    fn can_be_priced(&self) -> bool {
        let table_is_priced = self.model.ple_table_dtype != DType::Bf16 || self.parallel.ple_table_residency == PleTableResidency::Device;
        self.verify_width() <= 8 && table_is_priced
    }

    fn evaluate_both(&self, before: &Qwen4ExpVllmSpeculativeModel, after: &UnisonQwen4ExpModel, batch: &SpeculativeArchInput) -> [Evaluated; 2] {
        [
            Evaluated::new(before.cost_tree(), |slots, scratch, inputs| before.eval_speculative_iter_with_inputs(batch, slots, scratch, inputs)),
            Evaluated::new(after.forward_program().tree().clone(), |slots, scratch, inputs| after.eval_speculative_iter_with_inputs(batch, slots, scratch, inputs)),
        ]
    }
}

/// 公开部署，和每个旋钮、每条结构分支各一个变体。
fn deployments() -> Vec<Deployment> {
    vec![
        Deployment::public(),
        // 对齐实验（presets/alignment/qwen38_flash_next_nvfp4_b200_tp1）另外两种 chunk 的捕获尺寸。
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

// ───────────────────────── 批次 ─────────────────────────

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
        dsa_cp: Vec::new(),
    }
}

/// 每种批次一次迭代；请求数按 verify 宽度 4 选在各个门槛两侧，别的宽度下照样是合法批次。
fn batches(deployment: &Deployment) -> Vec<(&'static str, SpeculativeArchInput)> {
    let (draft_tokens, width, limit) = (deployment.parallel.draft_tokens, deployment.verify_width(), deployment.parallel.max_model_len);
    let verifies = |count: u32, first_context: u32| -> Vec<SpeculativeDecodeInput> {
        contexts(count, first_context).into_iter().enumerate()
            .map(|(index, kv_len)| SpeculativeDecodeInput { kv_len: kv_len.min(limit), query_len: width, committed_rows: 1 + index as u32 % width })
            .collect()
    };
    // 裁短的 verify 一定停在 max_model_len - 1；rows 超过 draft 数时取 draft 数（仍是裁短的）。
    let clipped = |rows: u32| SpeculativeDecodeInput { kv_len: limit - 1, query_len: rows.min(draft_tokens), committed_rows: 1 };
    let with_clipped = |count: u32, clipped_rows: &[u32]| verifies(count, 3000).into_iter().chain(clipped_rows.iter().map(|&rows| clipped(rows))).collect::<Vec<_>>();
    let it = |prefills: &[(u32, u32)], decodes: Vec<SpeculativeDecodeInput>| step(draft_tokens, prefills, decodes);
    vec![
        ("decode 1 个请求", it(&[], verifies(1, 900))),
        ("decode 20 行补齐到 24", it(&[], verifies(5, 900))),
        ("decode 正好 24 行", it(&[], verifies(6, 900))),
        ("decode 64 行，cooperative top-k 上限", it(&[], verifies(16, 5000))),
        ("decode 68 行，补齐后换 top-k", it(&[], verifies(17, 5000))),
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

// ───────────────────────── 结构和批次规则 ─────────────────────────

/// 每个部署的 kernel（kind、config、次数）、KV 布局和部署事实相同。
#[test]
fn kernels_and_layouts_match_original_arch() {
    let mut golden = Golden::open("qwen4_exp/kernels_and_layouts_match_original_arch");
    let bridge = PerfApiBridge::structure_only();
    for deployment in deployments() {
        let (before, after) = (deployment.build_original(false, &bridge), deployment.build_unison(false, &bridge));
        golden.original_kernels(deployment.name, &before.cost_tree());
        golden.check_kernels(deployment.name, after.forward_program().tree());
        golden.original_answer(deployment.name, speculative_answers(&before));
        golden.check_answer(deployment.name, speculative_answers(&after));
    }
    golden.finish();
}

/// 不查库：全部部署的全部批次里，每个 kernel 的 Input、执行与否、次数都相同；除目标模型的 `logits_reduce` 和单行遍里的 prefill 段，
/// 每个原 slot 至少在一个部署里执行过。
#[test]
fn launches_match_original_arch() {
    let mut golden = Golden::open("qwen4_exp/launches_match_original_arch");
    let bridge = PerfApiBridge::structure_only();
    let (mut run, mut seen) = (BTreeSet::new(), BTreeSet::new());
    for deployment in deployments() {
        let (before, after) = (deployment.build_original(false, &bridge), deployment.build_unison(false, &bridge));
        for (batch_name, batch) in batches(&deployment) {
            let [expected, actual] = deployment.evaluate_both(&before, &after, &batch);
            let context = format!("{} {batch_name}", deployment.name);
            golden.original(&context, &expected);
            golden.check(&context, &actual);
            for (slot, metrics) in expected.tree.slots.iter().zip(&expected.slots) {
                seen.insert(slot.name.clone());
                if metrics.coverage.contains(CoverageFlags::NO_COVERAGE) {
                    run.insert(slot.name.clone());
                }
            }
        }
    }
    let never_run: Vec<&String> = seen.difference(&run).collect();
    assert_eq!(never_run, ["qwen4.head.logits_reduce", "qwen4.mtp.recurrent.qsa.attention.attn_prefill_cfg", "qwen4.mtp.recurrent.qsa.indexer.logits_prefill"]);
    golden.finish();
}

/// 两边拒绝同样的输入，理由相同；对照用的批次都接受。
#[test]
fn check_input_matches_original_arch() {
    let bridge = PerfApiBridge::structure_only();
    let deployment = Deployment::public();
    let (before, after) = (deployment.build_original(false, &bridge), deployment.build_unison(false, &bridge));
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
        changed(&|input| input.draft_tokens = 2),
        changed(&|input| input.groups.clear()),
        changed(&|input| input.groups.push(input.groups[0].clone())),
        changed(&|input| input.groups[0].prefill_tokens += 1),
        changed(&|input| input.groups[0].decode_tokens -= 1),
        changed(&|input| input.groups[0].batch_tokens += 1),
        overflowing_context,
        step(3, &[(7, 0)], vec![]),
        step(3, &[(MAX_MODEL_LEN, 1)], vec![]),
        step(3, &[], vec![decode(3, 4)]),
        step(3, &[], vec![decode(9, 0)]),
        step(3, &[], vec![decode(9, 5)]),
        step(3, &[], vec![decode(MAX_MODEL_LEN + 1, 4)]),
        // 裁短的 verify 不在上下文上限处。
        step(3, &[], vec![decode(900, 2)]),
        step(3, &[], vec![]),
    ];
    let mut golden = Golden::open("qwen4_exp/check_input_matches_original_arch");
    golden.original_answer("rejected inputs", accepted(&rejected, |input| before.check_input(input)));
    golden.check_answer("rejected inputs", accepted(&rejected, |input| after.check_input(input)));
    golden.finish();
    for input in &rejected {
        assert_eq!(after.check_input(input).unwrap_err(), before.check_input(input).unwrap_err());
    }
    assert_eq!((before.check_input(&good), after.check_input(&good)), (Ok(()), Ok(())));
    for deployment in deployments() {
        let (before, after) = (deployment.build_original(false, &bridge), deployment.build_unison(false, &bridge));
        for (name, input) in batches(&deployment) {
            assert_eq!((before.check_input(&input), after.check_input(&input)), (Ok(()), Ok(())), "{} {name}", deployment.name);
        }
    }
}

/// 裁短的 verify 在 QSA、GDN、MTP 后几遍里的归类。
#[test]
fn clipped_verifies_are_classed_per_mixer() {
    let deployment = Deployment::public();
    let model = deployment.build_unison(false, &PerfApiBridge::structure_only());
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

// ───────────────────────── 数值 ─────────────────────────

/// 比较一个部署的全部批次，返回比较的次数。
fn compare_metrics(deployment: &Deployment, bridge: &PerfApiBridge, golden: &mut Golden) -> usize {
    let (before, after) = (deployment.build_original(deployment.uses_corpus, bridge), deployment.build_unison(deployment.uses_corpus, bridge));
    let before_tree = before.cost_tree();
    let mut never_run: BTreeSet<usize> = (0..before_tree.n_slots()).collect();
    let batches = batches(deployment);
    for (batch_name, batch) in &batches {
        let context = format!("{} {batch_name}", deployment.name);
        let [expected, actual] = deployment.evaluate_both(&before, &after, batch);
        assert!(expected.slots.iter().all(|slot| !slot.coverage.contains(CoverageFlags::NO_COVERAGE)), "{context}: 有 slot 没有 profile 行");
        golden.original(&context, &expected);
        golden.check(&context, &actual);
        never_run.retain(|&slot| expected.slots[slot].m.time_ms == 0.0);
    }
    let never_run: Vec<&str> = never_run.into_iter().map(|slot| before_tree.slots[slot].name.as_str()).collect();
    println!("{}: {} 个批次，从没执行的 slot {never_run:?}", deployment.name, batches.len());
    batches.len()
}

fn missing_rows(deployment: &Deployment) -> [Vec<String>; 2] {
    [
        missing_profile_rows(|bridge| drop(deployment.build_original(deployment.uses_corpus, bridge))),
        missing_profile_rows(|bridge| drop(deployment.build_unison(deployment.uses_corpus, bridge))),
    ]
}

/// 每个部署缺哪些 profile 行：两边相同，公开部署不缺。
#[test]
#[ignore = "需要 profile.db、Python perf_api 和本地 HF 缓存里的 corpus"]
fn qwen4_exp_missing_profile_rows() {
    for deployment in deployments().iter().filter(|deployment| deployment.can_be_priced()) {
        let [before, after] = missing_rows(deployment);
        println!("{} 缺行：{after:?}", deployment.name);
        assert_eq!(before, after, "{}", deployment.name);
    }
    assert!(missing_rows(&Deployment::public())[1].is_empty());
}

#[test]
#[ignore = "需要 profile.db、Python perf_api 和本地 HF 缓存里的 corpus"]
fn qwen4_exp_metrics_match_original_arch() {
    let bridge = PerfApiBridge::new().unwrap();
    let mut golden = Golden::open("qwen4_exp/qwen4_exp_metrics_match_original_arch");
    let mut compared = 0;
    for deployment in deployments() {
        if deployment.can_be_priced() && missing_rows(&deployment)[1].is_empty() {
            compared += compare_metrics(&deployment, &bridge, &mut golden);
        } else {
            println!("{}: 缺 profile 行或建不出，只比 Input", deployment.name);
        }
    }
    golden.finish();
    println!("共 {compared} 次迭代");
}

/// 每次求值的中位数时间（us），原 arch 对 DSL。
#[test]
#[ignore = "计时，用 --release"]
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
    let (before, after) = (deployment.build_original(true, &bridge), deployment.build_unison(true, &bridge));
    let timed = ["decode 64 行，cooperative top-k 上限", "decode 2048 行，最大捕获", "prefill 2048 行，最大捕获", "混合", "混合加裁短"];
    for (name, batch) in batches(&deployment).iter().filter(|(name, _)| timed.contains(name)) {
        let (mut slots, mut scratch) = (Vec::new(), Vec::new());
        let before_us = median_us(|| { std::hint::black_box(before.eval_speculative_iter(batch, &mut slots, &mut scratch)); });
        let after_us = median_us(|| { std::hint::black_box(after.eval_speculative_iter(batch, &mut slots, &mut scratch)); });
        let batch_us = median_us(|| drop(std::hint::black_box(after.batch_rules().iteration_batch(batch).unwrap())));
        println!("{name}: slots {} → {}  中位数 {before_us:.2} → {after_us:.2} us（其中构造批次 {batch_us:.2}）", before.cost_tree().n_slots(), after.forward_program().n_slots());
    }
}
