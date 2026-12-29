//! What the program launches, holds and refuses, without profile.db.

use super::*;
use contract::kv_layout::PartStorage;
use model_testing::test_support::{assert_same_work, call_configs, call_inputs, call_ran, median_eval_us, median_us, repository_root, Evaluated};
use serde_json::{json, Value};

use crate::config::{expert_placement, DcpExchange};
use crate::programs::official::{self, config::{OfficialStack, Plan}};
use crate::programs::pipeline;
use language::compile::listing;
use language::workspace::WorkspaceParams;
use crate::tests::{
    chunk_input, decodes, demand, evaluate_iterwise, evaluate_speculative, groups_of, iterwise_input, load_draft, load_target, parallel, report, report_demand,
    speculative_input, Group,
};

fn tensor_parallel(tp: u16, draft_tokens: u32, max_batch_tokens: u32) -> MinimaxM4Parallel {
    MinimaxM4Parallel { fused_ag_min_rows: 0, fused_rs_min_rows: 0, max_batch_tokens, ..report(tp, 1, draft_tokens) }
}

fn owner(tp: u16, dp: u16, draft_tokens: u32) -> MinimaxM4Parallel {
    MinimaxM4Parallel { attention: AttentionPlacement::RequestOwned, ..report(tp, dp, draft_tokens) }
}

fn context_parallel(tp: u16) -> MinimaxM4Parallel {
    MinimaxM4Parallel { attention: AttentionPlacement::ContextParallel, ..report(tp, 8 / tp, 0) }
}

fn decode_context_parallel(exchange: DcpExchange) -> MinimaxM4Parallel {
    MinimaxM4Parallel { attention: AttentionPlacement::DecodeContextParallel { exchange }, attention_prologue: AttentionPrologue::Separate, ..report(8, 1, 7) }
}

fn separate(parallel: MinimaxM4Parallel) -> MinimaxM4Parallel {
    MinimaxM4Parallel { attention_prologue: AttentionPrologue::Separate, ..parallel }
}

fn build_model(name: &str, parallel: &MinimaxM4Parallel, folding: LayerFolding, bridge: &PerfApiBridge) -> UnisonMinimaxM4Model {
    let (model, draft) = (load_target(), load_draft());
    let demand = report_demand(&model, parallel.ep_size());
    build(name.to_string(), &model, &draft, parallel.clone(), &demand, None, folding, bridge).unwrap()
}

#[test]
fn kv_layout_replicates_the_shared_vector_and_indexer_on_tp_ranks() {
    let m = load_target();
    let d = load_draft();
    let tp8 = kv_cache_layout_placed(&m, &d, 8, false);
    tp8.check_placement(8).unwrap();
    tp8.validate().unwrap();
    assert_eq!(tp8.parts[0].name, "msa2_kv");
    assert_eq!(tp8.parts[0].per_gpu_bytes_per_entry(), 68.0 * 256.0);
    assert_eq!(tp8.parts[1].name, "msa2_index");
    assert_eq!(tp8.parts[1].per_gpu_bytes_per_entry(), 68.0 * 72.0);
    // The draft's one KV head (K and V, 256-d BF16) is replicated on every
    // TP rank and kept out of the shared pool.
    assert_eq!(
        tp8.parts[2].per_gpu_bytes_per_entry(),
        5.0 * 2.0 * 256.0 * 2.0
    );
    assert_eq!(tp8.parts[2].overhead.stored_in, PartStorage::OwnPool);
    let dp = kv_cache_layout_placed(&m, &d, 1, false);
    dp.check_placement(1).unwrap();
    assert_eq!(dp.parts[0].per_gpu_bytes_per_entry(), 68.0 * 256.0);
    // A target-only model holds no draft part.
    let target = build("m4".into(), &m, &d, MinimaxM4Parallel { draft_tokens: 0, ..parallel(1, 8) }, &demand(&m), None, LayerFolding::AllIdentical,
        &PerfApiBridge::structure_only().answering_misses()).unwrap();
    assert_eq!(
        SpeculativeUnifiedModel::kv_cache_layout(&target)
            .parts
            .len(),
        2
    );
}

/// The owner holds its requests' whole KV and index cache: one shard, no
/// replication, the same per-entry bytes as one DP rank.
#[test]
fn owner_kv_layout_places_each_request_on_one_rank() {
    let (m, d) = (load_target(), load_draft());
    let model = build("m4".into(), &m, &d, owner(8, 1, 7), &demand(&m), None, LayerFolding::AllIdentical, &PerfApiBridge::structure_only().answering_misses()).unwrap();
    let layout = SpeculativeUnifiedModel::kv_cache_layout(&model);
    layout.check_placement(1).unwrap();
    assert_eq!(layout.parts[0].name, "msa2_kv");
    assert_eq!(layout.parts[0].per_gpu_bytes_per_entry(), 68.0 * 256.0);
    assert_eq!(layout.parts[1].per_gpu_bytes_per_entry(), 68.0 * 72.0);
    assert_eq!(
        layout.parts[2].per_gpu_bytes_per_entry(),
        5.0 * 2.0 * 256.0 * 2.0
    );
}

#[test]
fn dcp_needs_one_group_and_the_separate_prologue() {
    let (m, d) = (load_target(), load_draft());
    let dcp = |tp_size, dp_size| MinimaxM4Parallel { tp_size, dp_size, ..decode_context_parallel(DcpExchange::Fused { sync_ns: 20_340 }) };
    let fused = MinimaxM4Parallel { attention_prologue: AttentionPrologue::Fused, ..dcp(8, 1) };
    for p in [fused, dcp(4, 2), dcp(1, 1)] {
        assert!(build("x".into(), &m, &d, p, &demand(&m), None, LayerFolding::AllIdentical, &PerfApiBridge::structure_only().answering_misses()).is_err());
    }
    assert!(AttentionPlacement::parse("dcp", "fused", 0.0).is_err());
    assert!(AttentionPlacement::parse("ring", "fused", 1.0).is_err());
    assert_eq!(AttentionPlacement::parse("owner", "fused", 0.0).unwrap(), AttentionPlacement::RequestOwned);
}

// ───────────────────────── Exchanges and splits ─────────────────────────

fn build_structure(parallel: MinimaxM4Parallel) -> UnisonMinimaxM4Model {
    let model = load_target();
    build("m4".into(), &model, &load_draft(), parallel, &demand(&model), None, LayerFolding::AllIdentical, &PerfApiBridge::structure_only().answering_misses()).unwrap()
}

/// The call runs with these values, in this order, in every group of identical layers.
fn assert_every_layer_group(evaluated: &Evaluated, call: &str, field: &str, expected: &[u32]) {
    let values = call_inputs(evaluated, call, field);
    assert!(values.len() % expected.len() == 0 && values.chunks(expected.len()).all(|values| values == json!(expected).as_array().unwrap()), "{call} {field}: {values:?}, expected {expected:?}");
}

/// One 8192-row chunk after a 64K prefix at every projection width: the prefix is broadcast once at its KV + index bytes, each rank attends
/// its own 1024-row segment, and the exchanges carry the slices the width leaves off-rank.
#[test]
fn cp_prefill_splits_a_chunk_over_eight_ranks() {
    for tensor_parallel_size in [1_u16, 2, 4, 8] {
        let model = build_structure(context_parallel(tensor_parallel_size));
        assert_eq!((IterwiseUnifiedModel::gpus_per_replica(&model), IterwiseUnifiedModel::num_attn_dp_groups(&model), IterwiseUnifiedModel::num_attn_shards(&model)), (8, 1, 8));
        assert_eq!(IterwiseUnifiedModel::prefix_redistribution(&model), PrefixRedistribution::WholePrefix);
        for broadcast in [vec![65_536], vec![]] {
            let evaluated = evaluate_iterwise(&model, &chunk_input(&[(65_536, 8192)], &broadcast));
            // 68 layers x (256 B KV + 72 B index key per 4 tokens).
            assert_eq!(call_ran(&evaluated, "prefix_broadcast"), !broadcast.is_empty());
            if !broadcast.is_empty() {
                assert_eq!(call_inputs(&evaluated, "prefix_broadcast", "bytes_per_peer"), [65_536 * 68 * (256 + 18)]);
            }
            assert_every_layer_group(&evaluated, "new_kv_all_gather", "bytes_per_peer", &[1024 * 274]);
            if tensor_parallel_size == 1 {
                assert!(evaluated.tree.slots.iter().all(|slot| !slot.name.ends_with(".q_to_rows") && !slot.name.ends_with(".o_to_heads")));
            } else {
                // Each rank's rows x the heads of one rank x (256 B of q, 192 B of v).
                let heads = 128 / u32::from(tensor_parallel_size);
                assert_every_layer_group(&evaluated, "q_to_rows", "bytes_per_peer", &[1024 * heads * 256]);
                assert_every_layer_group(&evaluated, "o_to_heads", "bytes_per_peer", &[1024 * heads * 192]);
            }
            assert_every_layer_group(&evaluated, "attn_prefill", "num_rows", &[1024; 8]);
            assert_every_layer_group(&evaluated, "attn_prefill", "context_len", &[1, 2, 3, 4, 5, 6, 7, 8].map(|rank| 65_536 + rank * 1024));
            assert_every_layer_group(&evaluated, "moe.mega_moe", "num_tokens", &[1024]);
            assert_every_layer_group(&evaluated, "moe.mega_moe", "group_tokens", &[8192]);
            // One sampled row, on the group that holds the chunk's end.
            let sampled: Vec<&Value> = evaluated.tree.slots.iter().zip(&evaluated.inputs).filter(|(slot, _)| slot.name == "m4.lm_head").map(|(_, input)| &input["m"]).collect();
            let (last, others) = sampled.split_last().unwrap();
            assert!(*last == 1 && others.iter().all(|&rows| rows == 0), "{sampled:?}");
        }
    }
}

/// Uneven segments: projections see their group's rows, norms and exchanges its busiest rank, the KV gather the busiest rank of all.
#[test]
fn projections_see_the_group_and_the_kv_gather_all_ranks() {
    // By hand, with segments that end on 4-token windows and request i starting on rank i:
    // rank 0 (7,1) (8,1) | rank 1 (124,2) | rank 2 (8,4) | rank 4 (12,4) (123,1) | rank 6 (16,4) | rank 7 (20,4).
    let chunks = [(7, 17), (8, 1), (123, 3)];
    // (width, rows of each group with rows, rows of its busiest rank).
    let widths: [(u16, &[u32], &[u32]); 4] = [(1, &[2, 2, 4, 5, 4, 4], &[2, 2, 4, 5, 4, 4]), (2, &[4, 4, 5, 8], &[2, 4, 5, 4]), (4, &[8, 13], &[4, 5]), (8, &[21], &[5])];
    for (tensor_parallel_size, group_rows, busiest_rows) in widths {
        let evaluated = evaluate_iterwise(&build_structure(context_parallel(tensor_parallel_size)), &chunk_input(&chunks, &[]));
        // Rank 4 has the most rows, 5, and fills two windows, at 16 and 124.
        assert_every_layer_group(&evaluated, "new_kv_all_gather", "bytes_per_peer", &[5 * 256 + 2 * 72]);
        assert_every_layer_group(&evaluated, "attn_prefill", "num_rows", &[2, 2, 4, 5, 4, 4]);
        assert_every_layer_group(&evaluated, "in_norm", "m", busiest_rows);
        if tensor_parallel_size == 1 {
            assert_every_layer_group(&evaluated, "qkv_index_proj", "m", group_rows);
        } else {
            let heads = 128 / u32::from(tensor_parallel_size);
            let bytes = |per_head: u32| busiest_rows.iter().map(|rows| rows * heads * per_head).collect::<Vec<_>>();
            assert_every_layer_group(&evaluated, "q_proj", "m", group_rows);
            assert_every_layer_group(&evaluated, "kv_index_proj", "m", &[2, 2, 4, 5, 4, 4]);
            assert_every_layer_group(&evaluated, "q_to_rows", "bytes_per_peer", &bytes(256));
            assert_every_layer_group(&evaluated, "o_to_heads", "bytes_per_peer", &bytes(192));
        }
    }
}

#[test]
fn cp_prefill_refuses_what_it_does_not_run() {
    let model = build_structure(context_parallel(8));
    let check = |input: &UnifiedArchInput| IterwiseUnifiedModel::check_input(&model, input);
    // Uneven chunks, one shorter than the ranks.
    let short = [(7, 17), (8, 1), (123, 3)];
    evaluate_iterwise(&model, &chunk_input(&short, &[8, 123]));
    assert!(check(&chunk_input(&short, &[99])).is_err(), "no such prefix");
    assert!(check(&chunk_input(&short, &[8, 8])).is_err(), "one request each");
    assert!(check(&chunk_input(&[(0, 8)], &[0])).is_err(), "nothing resident");
    assert!(check(&chunk_input(&[(0, 8193)], &[])).is_err(), "over budget");
    assert!(check(&chunk_input(&[(0, 0)], &[])).is_err(), "no rows");
    assert!(check(&chunk_input(&[(1 << 20, 1)], &[])).is_err(), "over the context");
    let mut decode = chunk_input(&short, &[]);
    decode.groups[0].decode_kv_lens = vec![100];
    assert!(check(&decode).is_err(), "decode rows");
    let (target, draft) = (load_target(), load_draft());
    let drafting = MinimaxM4Parallel { draft_tokens: 7, ..context_parallel(8) };
    assert!(build("m4".into(), &target, &draft, drafting, &demand(&target), None, LayerFolding::AllIdentical, &PerfApiBridge::structure_only().answering_misses()).is_err());
}

/// A TP group gathers what it read from the host tiers, each rank its 1/8 share; DP and the owner layout keep one copy per partition and
/// gather nothing.
#[test]
fn a_tp_prefill_gathers_its_tier_reads() {
    let model = build_structure(report(8, 1, 0));
    assert_eq!(IterwiseUnifiedModel::prefix_redistribution(&model), PrefixRedistribution::TierReads);
    assert!(!call_ran(&evaluate_iterwise(&model, &chunk_input(&[(200_000, 4096)], &[])), "tier_read_all_gather"));
    for read in [100_000_u64, 200_000] {
        let evaluated = evaluate_iterwise(&model, &chunk_input(&[(200_000, 4096)], &[read as u32]));
        assert_eq!(call_inputs(&evaluated, "tier_read_all_gather", "bytes_per_peer"), [read * 68 * 274 / 8]);
    }
    // More than the request's prefix cannot have been read, nor one prefix twice.
    let accepts = |chunks: &[(u32, u32)], reads: &[u32]| IterwiseUnifiedModel::check_input(&model, &chunk_input(chunks, reads)).is_ok();
    assert!(!accepts(&[(200_000, 4096)], &[200_001]));
    assert!(!accepts(&[(200_000, 4096)], &[200_000, 200_000]));
    assert!(!accepts(&[(200_000, 2048), (1000, 2048)], &[100_000, 100_000]));
    assert!(accepts(&[(1000, 2048), (200_000, 2048)], &[100_000, 1000]));
    for parallel in [report(1, 8, 0), owner(8, 1, 0), owner(4, 2, 0)] {
        let model = build_structure(parallel);
        assert_eq!(IterwiseUnifiedModel::prefix_redistribution(&model), PrefixRedistribution::None);
        assert!(IterwiseUnifiedModel::cost_log_manifest(&model).slots.iter().all(|slot| !slot.name.contains("tier_read")));
    }
}

/// `indexer_split = rows`: the selection sees the last rank's slice (ceil(rows / 8) at full context, plus its decode requests), the keys stay
/// whole, and the block ids are all-gathered.
#[test]
fn tp8_rows_indexer_split_scores_a_slice_and_gathers_block_ids() {
    let input = speculative_input(&[Group { prefills: vec![(4096, 4096)], decodes: vec![(8192, 8); 4] }], 7);
    for (indexer_split, scored_rows) in [(IndexerSplit::Replicated, 4096), (IndexerSplit::Rows, 512)] {
        let evaluated = evaluate_speculative(&build_structure(MinimaxM4Parallel { indexer_split, ..separate(report(8, 1, 7)) }), &input);
        assert_every_layer_group(&evaluated, "indexer_prefill", "num_queries", &[scored_rows]);
        assert_every_layer_group(&evaluated, "indexer_prefill", "context_len", &[8192]);
        assert_every_layer_group(&evaluated, "index_key_compress", "num_tokens", &[4096]);
        if indexer_split == IndexerSplit::Rows {
            // Rank 7 is the busiest: 512 prefill rows + one 8-row decode request, 128 int32 block ids each.
            assert_every_layer_group(&evaluated, "indexer_select_ag", "bytes_per_peer", &[(512 + 8) * 128 * 4]);
        } else {
            assert!(evaluated.tree.slots.iter().all(|slot| !slot.name.contains("indexer_select_ag")));
        }
    }
    // One rank has nothing to gather.
    let one_rank = build_structure(MinimaxM4Parallel { indexer_split: IndexerSplit::Rows, ..separate(report(1, 8, 7)) });
    assert!(SpeculativeUnifiedModel::cost_log_manifest(&one_rank).slots.iter().all(|slot| !slot.name.contains("indexer_select_ag")));
}

/// Decode context parallelism: NCCL and none price the bytes of each exchange, fused the one-shot all-gather at the byte-equivalent BF16
/// hidden rows per rank plus a measured wait.
#[test]
fn exchange_pricing_modes_size_each_exchange() {
    let input = speculative_input(&[Group { prefills: vec![], decodes: vec![(65_536, 8); 8] }], 7);
    let evaluate = |exchange| evaluate_speculative(&build_structure(decode_context_parallel(exchange)), &input);
    // Own rows x (16 index heads x 72 + 256 + 72); all rows x 16 heads x 256; all rows x 128 x 8; all rows x 16 x (2 x 192 + 4).
    let exchanges = [("kv_index_all_gather", 8 * (16 * 72 + 256 + 72)), ("q_all_gather", 64 * 16 * 256), ("candidate_all_gather", 64 * 128 * 8), ("partial_all_to_all", 64 * 16 * (2 * 192 + 4))];
    let [nccl, off, fused] = [DcpExchange::Nccl, DcpExchange::Off, DcpExchange::Fused { sync_ns: 20_340 }].map(evaluate);
    for (call, bytes) in exchanges {
        assert_every_layer_group(&nccl, call, "bytes_per_peer", &[bytes]);
        // Off keeps the size on record and never runs the exchange.
        assert!(!call_ran(&off, call));
        let sizes: Vec<&Value> = off.tree.slots.iter().zip(&off.inputs).filter(|(slot, _)| slot.name == format!("m4.{call}")).map(|(_, input)| &input["bytes_per_peer"]).collect();
        assert!(!sizes.is_empty() && sizes.iter().all(|&size| *size == bytes), "{call}: {sizes:?}");
    }
    // Rows of 7168 BF16 columns: 11840, 262144, 65536 and 397312 B over 14336, rounded up.
    for ((call, _), rows) in exchanges.into_iter().zip([1, 19, 5, 28]) {
        assert!(call_inputs(&fused, call, "per_rank_tokens").iter().all(|ranks| *ranks == json!(vec![rows; 8])), "{call}");
    }
    // Without a profile.db only the waits take time: 20.34 us in each of the 68 layers.
    let waits = fused.total.m.time_ms - nccl.total.m.time_ms;
    assert!((waits - 68.0 * 0.020_34).abs() < 1e-4, "{waits}");
    // The merge of a row reads 8 ranks x 16 heads x 388 B and writes 16 heads x 192 B. It is priced on a copy of 1024 B in, 1024 B out.
    assert_eq!(call_configs(&nccl.tree, "combine", &["input_bytes_per_token", "output_bytes_per_token"]), json!([[1024, 1024]]));
    assert_every_layer_group(&nccl, "combine", "num_tokens", &[64 * (8 * 16 * 388 + 16 * 192) / 2048]);
}

/// 262144 tokens = 16384 blocks, 2048 per rank, and 640 tokens = 40 blocks, 5 per rank.
#[test]
fn dcp_kernels_see_one_ranks_share_of_each_context() {
    let input = speculative_input(&[Group { prefills: vec![], decodes: vec![(262_144, 8), (640, 8)] }], 7);
    let evaluated = evaluate_speculative(&build_structure(decode_context_parallel(DcpExchange::Nccl)), &input);
    // The merge sees 8 lists of min(2048, 128) candidates.
    assert_every_layer_group(&evaluated, "candidate_merge", "num_rows", &[16]);
    assert_every_layer_group(&evaluated, "candidate_merge", "row_len", &[1024]);
    // The indexer scores the local contexts, at their mean.
    assert_every_layer_group(&evaluated, "indexer_decode.official", "context_len", &[(32_768 + 80) / 2]);
}

/// A stage hands on three BF16 hidden states per row (the report's eq. 6) of all four DP ranks.
/// Every rank can fill its own budget in one step, so the group's collectives are measured up to all of them together.
#[test]
fn collectives_cover_a_step_with_every_budget_full() {
    let (budget, chunk) = (8192_u64, (0, 8192));
    // (deployment, chunks of one step, rows its projection group can hold).
    let deployments = [(owner(8, 1, 0), vec![chunk; 8], 8 * budget), (owner(4, 2, 0), vec![chunk; 8], 4 * budget), (report(8, 1, 0), vec![chunk], budget), (context_parallel(8), vec![chunk], budget),
        (context_parallel(4), vec![chunk], budget / 2)];
    for (parallel, chunks, group_rows) in deployments {
        let context = format!("{:?} tp{}", parallel.attention, parallel.tp_size);
        let is_owner = parallel.attention == AttentionPlacement::RequestOwned;
        let groups = chunks.iter().map(|&chunk| Group { prefills: vec![chunk], decodes: vec![] }.iterwise()).collect();
        let evaluated = evaluate_iterwise(&build_structure(parallel), &iterwise_input(groups, vec![]));
        let mut full = 0;
        for (slot, input) in evaluated.tree.slots.iter().zip(&evaluated.inputs) {
            let (Some(limit), Some(ranks)) = (slot.kernel_config["max_total_tokens"].as_u64(), input["per_rank_tokens"].as_array()) else { continue };
            let rows: u64 = ranks.iter().map(|rows| rows.as_u64().unwrap()).sum();
            assert!(rows <= limit, "{context} {}: {rows} rows over {limit}", slot.name);
            if is_owner {
                assert_eq!(limit, group_rows, "{context} {}", slot.name);
            }
            full += u32::from(rows == group_rows);
        }
        assert!(full > 0, "{context}: no collective saw the full group");
    }
}

/// The two foldings differ only in the shape of the cost tree.
#[test]
fn layer_folding_keeps_the_work() {
    let input = speculative_input(&[Group { prefills: vec![(10, 90)], decodes: decodes(4, 300, 8) }], 7);
    let evaluate = |folding| evaluate_speculative(&build_model("tp8", &tensor_parallel(8, 7, 8192), folding, &PerfApiBridge::structure_only().answering_misses()), &input);
    assert_same_work(&evaluate(LayerFolding::AdjacentIdentical), &evaluate(LayerFolding::AllIdentical));
}

/// Inputs and deployments that must be rejected.
#[test]
fn rejects_bad_inputs_and_deployments() {
    let bridge = PerfApiBridge::structure_only().answering_misses();
    let bad = |group: Group| speculative_input(&[group], 7);
    let good = Group { prefills: vec![], decodes: vec![(100, 8)] };
    let mut wrong_rows = bad(good.clone());
    wrong_rows.groups[0].batch_tokens += 1;
    let inputs = [
        bad(Group::default()),
        bad(Group { prefills: vec![(5, 0)], decodes: vec![] }),
        bad(Group { prefills: vec![(1 << 20, 1)], decodes: vec![] }),
        bad(Group { prefills: vec![], decodes: vec![(0, 8)] }),
        bad(Group { prefills: vec![], decodes: vec![((1 << 20) + 1, 8)] }),
        speculative_input(&[good.clone()], 6),
        speculative_input(&[good.clone(), good.clone()], 7),
        wrong_rows,
    ];
    let model = build_model("tp8", &tensor_parallel(8, 7, 8192), LayerFolding::AllIdentical, &bridge);
    for (index, input) in inputs.iter().enumerate() {
        assert!(SpeculativeUnifiedModel::check_input(&model, input).is_err(), "input {index}");
    }
    let model = build_model("dcp8", &decode_context_parallel(DcpExchange::Nccl), LayerFolding::AllIdentical, &bridge);
    let prefill = bad(Group { prefills: vec![(0, 9)], decodes: vec![] });
    assert!(SpeculativeUnifiedModel::check_input(&model, &prefill).is_err());

    let deployments = [
        MinimaxM4Parallel { tp_size: 0, ..report(1, 1, 7) },
        report(3, 1, 7),
        report(1, 8, 8),
        report(1, 5, 7),
        owner(1, 8, 7),
        MinimaxM4Parallel { indexer_split: IndexerSplit::Rows, ..owner(8, 1, 7) },
        MinimaxM4Parallel { dp_size: 2, tp_size: 4, ..decode_context_parallel(DcpExchange::Nccl) },
        MinimaxM4Parallel { attention_prologue: AttentionPrologue::Fused, ..decode_context_parallel(DcpExchange::Nccl) },
        MinimaxM4Parallel { draft_tokens: 7, ..context_parallel(8) },
        MinimaxM4Parallel { expert_placement: expert_placement(32, false), ..report(1, 64, 7) },
    ];
    let (model, draft) = (load_target(), load_draft());
    let demand = demand(&model);
    for (index, parallel) in deployments.into_iter().enumerate() {
        assert!(build("m4".into(), &model, &draft, parallel, &demand, None, LayerFolding::AllIdentical, &bridge).is_err(), "deployment {index}");
    }
}

/// Time of one evaluation: the median. Run in release:
/// `cargo test --release -p model-minimax-m4 tests::evaluation_time -- --ignored --nocapture`.
#[test]
#[ignore = "timing; needs profile_db and --release"]
fn evaluation_time() {
    fn print_time(name: &str, slots: usize, median: f64) {
        println!("TIME {name:16} slots {slots}  median {median:.2} us");
    }
    fn time_speculative(name: &str, slots: usize, model: &dyn SpeculativeUnifiedModel, input: &SpeculativeArchInput) {
        print_time(name, slots, median_us(|slots, scratch| model.eval_speculative_iter(input, slots, scratch)));
    }
    let bridge = PerfApiBridge::new().unwrap();
    let (model, draft) = (load_target(), load_draft());
    let decode = |requests: u32| Group { prefills: vec![], decodes: decodes(requests, 60_000, 8) };
    let speculative = [
        ("dec_tp8", separate(tensor_parallel(8, 7, 8192)), decode(64)),
        ("dec_dp8", report(1, 8, 7), decode(8)),
        ("dec_ep64_r64", MinimaxM4Parallel { expert_placement: expert_placement(64, false), ..report(1, 64, 7) }, decode(8)),
        ("dec_owner_g8", owner(8, 1, 7), decode(8)),
        ("dec_dcp8", decode_context_parallel(DcpExchange::Fused { sync_ns: 20_340 }), decode(64)),
    ];
    for (name, parallel, group) in speculative {
        let input = speculative_input(&groups_of(&[group], parallel.attn_dp_groups()), 7);
        let built = build_model(name, &parallel, LayerFolding::AllIdentical, &bridge);
        time_speculative(name, built.forward_program().n_slots(), &built, &input);
    }
    let prefill = |groups: usize| iterwise_input(vec![Group { prefills: vec![(100_000, 4096), (0, 2048)], decodes: vec![] }.iterwise(); groups], vec![]);
    for (name, parallel) in [("pf_tp8", MinimaxM4Parallel { indexer_split: IndexerSplit::Rows, ..separate(tensor_parallel(8, 0, 8192)) }), ("pf_cp8", context_parallel(8)), ("pf_cp1", context_parallel(1))] {
        let built = build_model(name, &parallel, LayerFolding::AllIdentical, &bridge);
        print_time(name, built.forward_program().n_slots(), median_eval_us(&built, &prefill(1)));
    }
    let pipeline = pipeline::Pipeline::build("pp2dp4".into(), &model, &draft, report(1, 4, 0), &report_demand(&model, 4), 2, LayerFolding::AllIdentical, &bridge).unwrap();
    for (index, stage) in pipeline.stages().iter().enumerate() {
        print_time(&format!("pf_pp2dp4 s{index}"), stage.cost_log_manifest().slots.len(), median_eval_us(&**stage, &prefill(4)));
    }
    for (stack, max_requests, pool_pages, requests) in [(OfficialStack::Dcp8, 1, None, 1), (OfficialStack::Tp7Batch, 64, Some(5125), 1), (OfficialStack::Tp7Batch, 64, Some(5125), 64)] {
        let config = |file: &str| repository_root().join(file);
        let plan = Plan { stack, max_context: 1 << 20, max_requests, pool_pages, router_bias: None, request_block_popularity_file: None };
        let (target, draft) = (config("model/config/minimax_m4.json"), config("model/config/minimax_m4_dspark.json"));
        let built = official::build("official", "B300-SXM-288GB", &target, &draft, plan, 7, &bridge).unwrap();
        time_speculative(&format!("{} b{requests}", stack.name()), built.forward_program().n_slots(), &built, &speculative_input(&[decode(requests)], 7));
    }
}

/// The checkpoint's gate scores with a sigmoid; the measured gate scores with sqrtsoftplus. The listing says so at every layer.
#[test]
fn the_gate_is_marked_when_its_score_is_not_the_measured_one() {
    let bridge = PerfApiBridge::structure_only().answering_misses();
    let gates = |scoring_func: &str| {
        let model = MinimaxM4ModelCfg { scoring_func: scoring_func.into(), ..load_target() };
        let parallel = report(1, 8, 7);
        let input = speculative_input(&vec![Group { prefills: vec![], decodes: decodes(1, 50_000, 8) }; 8], 7);
        let ((), runs) = listing::collect(Some(vec![0]), WorkspaceParams::default(), || {
            let built = build("m4".into(), &model, &load_draft(), parallel.clone(), &demand(&model), None, LayerFolding::AllIdentical, &bridge).unwrap();
            built.eval_speculative_iter(&input, &mut Vec::new(), &mut Vec::new());
        });
        let calls = runs[0]["calls"].as_array().unwrap();
        calls.iter().filter(|call| call["name"] == "gate").map(|call| call["approximations"].as_array().unwrap().len()).collect::<Vec<_>>()
    };
    assert_eq!(load_target().scoring_func, "sigmoid");
    let (own, measured) = (gates("sigmoid"), gates("sqrtsoftplus"));
    assert!(!own.is_empty() && own.iter().all(|&marks| marks == 1), "{own:?}");
    assert!(!measured.is_empty() && measured.iter().all(|&marks| marks == 0), "{measured:?}");
}

mod hisparse;
