//! Which collectives and decode launches an iteration takes, and how a pipeline splits the layers, against the engine's rules.

mod attention;
mod expert_exchange;
mod logits;

use super::*;
use super::config::{ErgoBackends, DEFAULT_FUSED_AG_MIN_ROWS, DEFAULT_FUSED_RS_MIN_ROWS};
use contract::{SpeculativeArchGroupInput, SpeculativeDecodeInput};
use model_shared::cuda_graphs::CudaGraphs;
use kernel::routing::RoutingDistribution;
use language::batch::BatchStep;
use model_testing::test_support::config_file;

fn load_target() -> ErgoModelCfg {
    ErgoModelCfg::from_json(&config_file("ergo_mxfp4.json")).unwrap()
}

fn load_draft() -> DsparkConfig {
    DsparkConfig::from_json(&config_file("ergo_dspark.json")).unwrap()
}

fn uniform_demand(model: &ErgoModelCfg) -> ExpertDemand {
    ExpertDemand::popularity(&RoutingDistribution::uniform(model.num_experts), model.num_moe_layers())
}

fn parallel(tp: u16, dp: u16, draft_tokens: u32) -> ErgoParallel {
    ErgoParallel {
        tp_size: tp,
        dp_size: dp,
        gpu_name: "NVIDIA B200".to_string(),
        max_model_len: 1 << 20,
        max_batch_tokens: 8192,
        graphs: CudaGraphs::default(),
        draft_tokens,
        fused_ag_min_rows: DEFAULT_FUSED_AG_MIN_ROWS,
        fused_rs_min_rows: DEFAULT_FUSED_RS_MIN_ROWS,
        residual: Default::default(),
        expert_exchange: None,
        attention: Default::default(),
        decode_kv_splits: None,
        all_reduce: Default::default(),
        logits_exchange: Default::default(),
        backends: ErgoBackends::default(),
    }
}

/// One group's step: prefill chunks, and the context of each request verifying 9 rows.
fn step(prefills: Vec<(u32, u32)>, decodes: Vec<u32>) -> SpeculativeArchInput {
    let (prefill_tokens, decode_tokens) = (prefills.iter().map(|chunk| chunk.1).sum::<u32>(), 9 * decodes.len() as u32);
    SpeculativeArchInput {
        draft_tokens: 8,
        groups: vec![SpeculativeArchGroupInput {
            batch_tokens: prefill_tokens + decode_tokens,
            prefill_tokens,
            decode_tokens,
            total_kv_len: decodes.iter().sum(),
            prefill_chunk_pairs: prefills,
            decode_requests: decodes.into_iter().map(|kv_len| SpeculativeDecodeInput { kv_len, query_len: 9, committed_rows: 1 }).collect(),
        }],
        tokens_per_source_rank: vec![],
        drafts_unused: false,
        dsa_cp: Vec::new(),
    }
}

/// vLLM's row limits on TP8: the fused all-gather + GEMM from 2048 rows, the fused GEMM + reduce-scatter from 1024.
#[test]
fn collectives_fuse_at_the_engine_row_thresholds() {
    let model = build("ergo".into(), &load_target(), Some(&load_draft()), parallel(8, 1, 8), &uniform_demand(&load_target()), LayerFolding::AllIdentical, &PerfApiBridge::structure_only()).unwrap();
    let batch = |step: SpeculativeArchInput| model.rules.speculative(&step).unwrap();
    let launched = |batch: &IterationBatch| {
        let program = model.forward_program();
        program.tree().slots.iter().zip(program.slot_launches(batch)).filter(|(_, launches)| launches.is_some()).map(|(slot, _)| slot.name.clone()).collect::<Vec<_>>()
    };
    for (rows, gathered, fused_gather, scattered, fused_scatter) in [(512, 512, 0, 512, 0), (1024, 1024, 0, 0, 1024), (2048, 0, 2048, 0, 2048), (8192, 0, 8192, 0, 8192)] {
        let batch = batch(step(vec![(0, rows)], vec![]));
        let counts = [batch::GATHERED_ROWS, batch::FUSED_GATHER_ROWS, batch::SCATTERED_ROWS, batch::FUSED_SCATTER_ROWS].map(|source| batch.rank_batches[0].resolve_row_count(source));
        assert_eq!(counts, [gathered, fused_gather, scattered, fused_scatter], "{rows} rows");
        // The launches read the path the counts name.
        let names = launched(&batch);
        let runs = |name: &str| names.contains(&format!("ergo.{name}"));
        assert_eq!([runs("wqkv_ag"), runs("wqkv_gemm"), runs("wqkv_fused_ag")], [gathered > 0, gathered > 0, fused_gather > 0], "{rows} rows");
        assert_eq!([runs("wo_gemm"), runs("wo_rs"), runs("wo_fused_rs")], [scattered > 0, scattered > 0, fused_scatter > 0], "{rows} rows");
    }

    // The two contexts past twice the mean leave the main decode launch: the longest alone, then the other.
    let skewed = [vec![512; 12], vec![65_536, 40_000]].concat();
    let batch = batch(step(vec![], skewed));
    let contexts = |name: &'static str| batch.rank_batches[0].step(BatchStep::Named(name)).decode_kv_lens();
    assert_eq!(contexts(batch::DECODE_MAIN), [512; 12]);
    assert_eq!((contexts(batch::DECODE_LONGEST), contexts(batch::DECODE_LONG)), (vec![65_536], vec![40_000]));
    let program = model.forward_program();
    for tier in ["ergo.attn_decode_tier0", "ergo.attn_decode_tier1"] {
        let launches = program.tree().slots.iter().zip(program.slot_launches(&batch)).filter(|(slot, _)| slot.name == tier);
        let sizes: Vec<_> = launches.map(|(_, launches)| serde_json::to_value(&launches.unwrap().inputs[0]).unwrap()["batch_size"].as_u64().unwrap()).collect();
        assert!(!sizes.is_empty() && sizes.iter().all(|&size| size == 1), "{tier}: {sizes:?}");
    }
}

#[test]
fn pp8_layer_split_and_kv_layout() {
    let m = load_target();
    let ranges = model_shared::pipeline::pp_indices(m.num_hidden_layers, 8);
    assert_eq!(ranges.len(), 8);

    let mut total_dense = 0;
    let mut total_swa_moe = 0;
    let mut total_global_moe = 0;

    for range in ranges.iter().copied() {
        assert_eq!(range.1 - range.0, 8);
        let c = pipeline::ErgoStageLayerCounts::of(range, &m);
        assert_eq!(c.global_layers(), 2);
        assert_eq!(c.swa_layers(), 6);
        total_dense += c.dense_swa + c.dense_global;
        total_swa_moe += c.swa_moe;
        total_global_moe += c.global_moe;

        // Every PP8 stage has identical Pool 0 KV footprint:
        // 2 global FP8 layers = 4,096 B/tok; 6 SWA-512 BF16 layers = 24,576 B/tok.
        let kv = pipeline::stage_kv_cache_layout(&m, c);
        assert_eq!(kv.parts.len(), 2);
        assert_eq!(kv.parts[0].per_gpu_bytes_per_entry(), 4096.0);
        assert_eq!(kv.parts[1].per_gpu_bytes_per_entry(), 24_576.0);
        assert_eq!(kv.engine.block_tokens, Some(32));
        assert_eq!(kv.engine.fixed_device_bytes, 262_144);
    }
    assert_eq!(total_dense, 1);
    assert_eq!(total_swa_moe, 47);
    assert_eq!(total_global_moe, 16);
}

/// The engine keys decode graphs by requests and the others by tokens (7fd7b0f93, `CudaGraphManager.dispatch`): 7 requests of 9 rows run
/// as 8, not in the 64-token graph, and attention runs all 8. An eighth of the padded rows enters the MoE of each rank; only the real rows go to
/// experts.
#[test]
fn a_decode_step_pads_its_requests_and_a_mixed_one_its_tokens() {
    let graphs = CudaGraphs::from_split_sizes(&[64, 80, 1024], &[6, 8], 9);
    let rules = BatchRules { parallel: ErgoParallel { graphs, ..parallel(8, 1, 8) }, draft_window: 0 };
    let rows = |prefills, decodes| {
        let batch = rules.speculative(&step(prefills, decodes)).unwrap();
        let expert_rank = batch.step(BatchStep::Named(batch::EXPERT_RANK));
        let attention_requests = batch.step(BatchStep::Rank(0)).step(BatchStep::Named(batch::DECODE_MAIN)).decode_requests.len();
        (batch.step(BatchStep::Rank(0)).padded_token_count, attention_requests, expert_rank.padded_token_count, expert_rank.token_count)
    };
    assert_eq!(rows(vec![], vec![500; 7]), (72, 8, 9, 8));
    assert_eq!(rows(vec![(0, 10)], vec![500; 7]), (80, 7, 10, 10));
    assert_eq!(rows(vec![(0, 1100)], vec![]), (1100, 0, 138, 138));
}

fn replicated(dp: u16) -> Result<UnisonErgoModel, BuildError> {
    with_layout(dp, config::ResidualLayout::Replicated)
}

fn with_layout(dp: u16, residual: config::ResidualLayout) -> Result<UnisonErgoModel, BuildError> {
    let graphs = CudaGraphs::from_split_sizes(&[], &[4, 8], 9);
    let deployment = ErgoParallel {
        residual,
        graphs,
        ..parallel(8, dp, 8)
    };
    build(
        "ergo".into(),
        &load_target(),
        Some(&load_draft()),
        deployment,
        &uniform_demand(&load_target()),
        LayerFolding::AllIdentical,
        &PerfApiBridge::structure_only(),
    )
}

#[test]
fn replicated_residual_keeps_full_rows_but_prices_one_expert_shard() {
    assert!(replicated(2).err().unwrap().to_string().contains("dp_size"));
    let model = replicated(1).unwrap();
    let program = model.forward_program();
    let slots = &program.tree().slots;
    for call in [
        "embed_rs",
        "wqkv_ag",
        "wqkv_fused_ag",
        "wo_rs",
        "wo_fused_rs",
        "up_ag",
        "down_rs",
        "final_ag",
        "aux_gather",
    ] {
        assert!(
            !slots.iter().any(|slot| slot.name == format!("ergo.{call}")),
            "{call}"
        );
    }
    let launches = |input| program.slot_launches(&model.rules.speculative(&input).unwrap());
    let extend = launches(step(vec![(0, 257)], vec![]));
    let verify = launches(step(vec![], vec![128; 4]));
    let padded = launches(step(vec![], vec![128; 7]));
    let mixed = launches(step(vec![(0, 40)], vec![128; 4]));
    let rows = |calls: &[Option<language::compile::SlotLaunches>], name: &str| -> Vec<u32> {
        slots
            .iter()
            .zip(calls)
            .filter(|(s, _)| s.name == format!("ergo.{name}"))
            .filter_map(|(_, l)| l.as_ref())
            .map(|l| match &l.inputs[0] {
                SlotInput::RmsNorm(i) => i.m,
                SlotInput::AllReduceFusion(i) => i.num_tokens,
                SlotInput::MegaMoeRelu2Postnorm(i) => i.num_tokens,
                _ => panic!("unexpected input for {name}"),
            })
            .collect()
    };
    for name in [
        "l0_in_norm",
        "shared_out_norm",
        "embed_ar.twoshot",
        "wo_ar.twoshot",
        "down_ar.twoshot",
        "shared_ar.twoshot",
        "routed_ar.twoshot",
    ] {
        let actual = rows(&extend, name);
        assert!(
            !actual.is_empty() && actual.iter().all(|&n| n == 257),
            "{name} {actual:?}"
        );
    }
    assert_eq!(rows(&extend, "mega_moe")[0], 33);
    assert!(rows(&extend, "packed_ar.twoshot").is_empty());
    assert_eq!(rows(&verify, "packed_ar.twoshot")[0], 72);
    assert!(rows(&verify, "routed_ar.oneshot").is_empty());
    assert_eq!(rows(&verify, "wo_ar.oneshot")[0], 36);
    assert_eq!(rows(&verify, "mega_moe")[0], 5);
    // Seven 9-row requests use the eight-request graph. The eighth slot has no expert work.
    assert_eq!(rows(&padded, "l0_in_norm")[0], 72);
    assert_eq!(rows(&padded, "packed_ar.twoshot")[0], 144);
    assert_eq!(rows(&padded, "mega_moe")[0], 8);
    assert_eq!(rows(&mixed, "shared_ar.twoshot")[0], 76);
    assert_eq!(rows(&mixed, "routed_ar.twoshot")[0], 76);
    assert!(rows(&mixed, "packed_ar.twoshot").is_empty());
}

#[test]
fn target_layout_preserves_draft_launches_and_inputs() {
    let sp = with_layout(1, config::ResidualLayout::SequenceParallel).unwrap();
    let full = replicated(1).unwrap();
    let fp8 = attention::target(config::ResidualLayout::Replicated, 8);
    for input in [
        step(vec![(0, 257)], vec![]),
        step(vec![], vec![128; 7]),
        step(vec![(0, 40)], vec![128; 4]),
    ] {
        let draft = |model: &UnisonErgoModel| {
            let batch = model.rules.speculative(&input).unwrap();
            let program = model.forward_program();
            program
                .tree()
                .slots
                .iter()
                .zip(program.slot_launches(&batch))
                .filter(|(slot, _)| slot.name.starts_with("ergo.draft."))
                .filter_map(|(slot, launch)| {
                    Some((
                        slot.name.clone(),
                        serde_json::to_value(launch?.inputs).unwrap(),
                    ))
                })
                .collect::<Vec<_>>()
        };
        let expected = draft(&sp);
        assert!(!expected.is_empty());
        assert_eq!(draft(&full), expected);
        assert_eq!(draft(&fp8), expected);
    }
}

#[test]
fn replicated_collectives_follow_message_size() {
    let model = replicated(1).unwrap();
    let program = model.forward_program();
    let slots = &program.tree().slots;
    for (rows, expected) in [
        (64, "oneshot"),
        (65, "twoshot"),
        (512, "twoshot"),
        (513, "nccl"),
    ] {
        let batch = model
            .rules
            .speculative(&step(vec![(0, rows)], vec![]))
            .unwrap();
        let names: Vec<_> = slots
            .iter()
            .zip(program.slot_launches(&batch))
            .filter_map(|(s, launch)| launch.and_then(|_| s.name.strip_prefix("ergo.embed_ar.")))
            .collect();
        assert_eq!(names, [expected]);
    }
}

#[test]
#[ignore = "requires B200 profile_db"]
fn replicated_evaluation_with_profile_db() {
    evaluate_with_profile_db(config::TargetAttention::MixedKv);
}

#[test]
#[ignore = "requires B200 P64 and fused FP8 QKV profile data"]
fn paged_fp8_evaluation_with_profile_db() {
    evaluate_with_profile_db(config::TargetAttention::PagedFp8);
}

fn evaluate_with_profile_db(attention: config::TargetAttention) {
    let deployment = ErgoParallel {
        attention,
        residual: config::ResidualLayout::Replicated,
        ..parallel(8, 1, 8)
    };
    let model = build(
        "ergo".into(),
        &load_target(),
        Some(&load_draft()),
        deployment,
        &uniform_demand(&load_target()),
        LayerFolding::AllIdentical,
        &PerfApiBridge::new().unwrap(),
    )
    .unwrap();
    let (mut slots, mut scratch, mut inputs) = (Vec::new(), Vec::new(), Vec::new());
    for input in [
        step(vec![(0, 1024)], vec![]),
        step(vec![], vec![128; 4]),
        step(vec![(0, 256)], vec![128; 4]),
    ] {
        let eval = model.eval_speculative_iter(&input, &mut slots, &mut scratch);
        assert!(eval.m.time_ms > 0.);
        let logged =
            model.eval_speculative_iter_with_inputs(&input, &mut slots, &mut scratch, &mut inputs);
        assert_eq!(logged.m.time_ms, eval.m.time_ms);
        assert_eq!(logged.m.energy_j, eval.m.energy_j);
        assert_eq!(logged.m.flops, eval.m.flops);
        assert_eq!(logged.m.bytes, eval.m.bytes);
    }
}
