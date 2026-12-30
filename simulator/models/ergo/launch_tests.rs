//! Which collectives and decode launches an iteration takes, and how a pipeline splits the layers, against the engine's rules.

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
