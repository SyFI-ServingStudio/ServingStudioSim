//! What a DP rank caches and how vLLM's data-parallel rules turn a scheduled batch into each rank's rows, against hand counts.

use contract::{ArchGroupInput, IterwiseUnifiedModel, SpeculativeArchGroupInput, SpeculativeArchInput, SpeculativeDecodeInput, UnifiedArchInput};
use kernel::expert_demand::ExpertDemand;
use kernel::routing::RoutingDistribution;
use kernel::PerfApiBridge;
use language::batch::{BatchStep, IterationBatch, RowCountSource};
use language::compile::LayerFolding;
use language::config_constants::ConfigConstants;
use crate::config::Glm53FlashModelCfg;
use model_testing::test_support::config_file;

use super::rules::Glm53FlashDpAttnEpParallel;
use super::moe::SCHEDULED_ROWS;
use super::model::{build, verify_rank_batches, UnisonGlm53FlashDpEpModel, ATTENTION_BATCH, LOGITS_ROWS};

/// Eager, no graph padding.
fn built(dp_size: u16) -> UnisonGlm53FlashDpEpModel {
    let model = Glm53FlashModelCfg::from_json(&config_file("glm53_flash.json")).unwrap();
    let parallel = Glm53FlashDpAttnEpParallel { dp_size, max_model_len: 131072, gpu_name: "NVIDIA B200".into(), cudagraph_capture_sizes: Vec::new(), kernel_path: Default::default() };
    let demand = ExpertDemand::popularity(&RoutingDistribution::uniform(288), 42);
    build("unified".into(), &model, &parallel, &demand, &ConfigConstants::default(), LayerFolding::AllIdentical, &PerfApiBridge::structure_only()).unwrap()
}

#[test]
fn a_rank_checkpoints_at_the_tp1_hybrid_block() {
    // All 64 KDA heads on one rank: vLLM's TP1 block (the TP arch's
    // `hybrid_block_tokens` test pins TP4 to the logged 2176).
    assert_eq!(built(4).kv_cache_layout().engine.block_tokens, Some(8576));
}

#[test]
fn kv_and_state_are_one_ranks_full_heads_not_replicated() {
    for dp in [4, 8] {
        let model = built(dp);
        let layout = model.kv_cache_layout();
        assert_eq!(layout.per_token_bytes(), 11 * (512 + 33));
        // The true state is (4 << 20) + 24576 * 3 * 2 bytes per layer.
        let kda = layout.parts.iter().find(|part| part.name == "kda").unwrap();
        assert_eq!(kda.bytes_per_entry, 34 * ((4 << 20) + 24576 * 3 * 2));
        assert_eq!(model.gpus_per_replica(), dp);
        assert_eq!(model.num_attn_dp_groups(), dp);
        assert_eq!(model.num_attn_shards(), 1);
    }
}

/// (prefill chunks, decode contexts) of each rank; every decode presents `width` rows.
type Ranks = [(Vec<(u32, u32)>, Vec<u32>); 4];

pub(super) fn verify_input(width: u32, ranks: Ranks) -> SpeculativeArchInput {
    let groups: Vec<_> = ranks.into_iter()
        .map(|(prefill_chunk_pairs, decodes)| {
            let prefill_tokens: u32 = prefill_chunk_pairs.iter().map(|&(_, appended)| appended).sum();
            let decode_tokens = decodes.len() as u32 * width;
            SpeculativeArchGroupInput {
                batch_tokens: prefill_tokens + decode_tokens,
                prefill_tokens,
                decode_tokens,
                prefill_chunk_pairs,
                decode_requests: decodes.into_iter().map(|kv_len| SpeculativeDecodeInput { kv_len, query_len: width, committed_rows: 1 }).collect(),
                total_kv_len: 0,
            }
        })
        .collect();
    SpeculativeArchInput { draft_tokens: width - 1, tokens_per_source_rank: groups.iter().map(|group| group.batch_tokens).collect(), groups, drafts_unused: false, dsa_cp: Vec::new() }
}

fn padded_rows(ranks: &[IterationBatch]) -> Vec<u32> {
    ranks.iter().map(|rank| rank.padded_token_count).collect()
}

#[test]
fn a_verify_clipped_at_the_model_limit_keeps_its_rows_outside_attention() {
    let limit = 131_072;
    for rows in 1..=3 {
        let mut input = verify_input(4, [(vec![], vec![5_000, limit - 1]), (vec![], vec![]), (vec![], vec![7_000]), (vec![], vec![limit - 1])]);
        for (rank, request) in [(0, 1), (3, 0)] {
            let group = &mut input.groups[rank];
            group.decode_requests[request].query_len = rows;
            group.decode_tokens -= 4 - rows;
            group.batch_tokens -= 4 - rows;
        }
        let ranks = verify_rank_batches(&input, 4, &[], false);
        // The idle rank runs one dummy request at the verify width; attention runs every request at that width.
        assert_eq!(padded_rows(&ranks), [4 + rows, 4, 4, rows]);
        let counts = |source| ranks.iter().map(|rank| rank.resolve_row_count(source)).collect::<Vec<_>>();
        assert_eq!(counts(RowCountSource::Named(SCHEDULED_ROWS)), [4 + rows, 0, 4, rows]);
        assert_eq!(counts(RowCountSource::Named(LOGITS_ROWS)), [4 + rows, 0, 4, rows]);
        let attention: Vec<_> = ranks.iter().map(|rank| rank.step(BatchStep::Named(ATTENTION_BATCH))).collect();
        assert_eq!(attention.iter().map(|batch| batch.decode_row_count()).collect::<Vec<_>>(), [8, 4, 4, 4]);
        assert_eq!(attention[3].decode_kv_lens(), [limit - 1]);
    }
}

/// vLLM's DP engine cores step together: an idle rank runs one dummy token, and either every rank pads to the busiest rank's CUDA
/// graph or every rank runs its own rows eagerly. Padding and dummy rows are not routed to experts.
#[test]
fn rank_batches_follow_the_vllm_dp_rules() {
    let attention = |rank: &IterationBatch| rank.step(BatchStep::Named(ATTENTION_BATCH)).clone();
    let scheduled = |ranks: &[IterationBatch]| ranks.iter().map(|rank| rank.resolve_row_count(RowCountSource::Named(SCHEDULED_ROWS))).collect::<Vec<_>>();
    let prefills = |pairs: [Option<(u32, u32)>; 4]| pairs.map(|pair| (Vec::from_iter(pair), vec![]));
    let verify = |width, sizes: &[u32], ranks| verify_rank_batches(&verify_input(width, ranks), width, sizes, false);

    // Eager: ragged rows, 8677 in all; the idle rank decodes one dummy token at KV length 1 and samples nothing.
    let eager = [Some((0, 8192)), Some((8192, 384)), None, Some((0, 100))];
    let ranks = verify(1, &[], prefills(eager));
    assert_eq!(padded_rows(&ranks), [8192, 384, 1, 100]);
    assert_eq!(padded_rows(&ranks).iter().sum::<u32>(), 8677);
    assert_eq!(ranks[2].resolve_row_count(RowCountSource::Named(LOGITS_ROWS)), 0);
    assert_eq!(attention(&ranks[2]).decode_kv_lens(), [1]);
    assert_eq!(attention(&ranks[1]).prefill_chunk_pairs, [(8192, 384)]);

    // The same batch on the deployment without a draft.
    let groups: Vec<_> = eager.into_iter()
        .map(|pair| {
            let rows = pair.map_or(0, |(_, appended)| appended);
            ArchGroupInput { batch_tokens: rows, prefill_tokens: rows, decode_tokens: 0, prefill_chunk_pairs: Vec::from_iter(pair), decode_kv_lens: vec![], total_kv_len: 0 }
        })
        .collect();
    let input = UnifiedArchInput { redistributed_prefix_tokens: Vec::new(), tokens_per_source_rank: groups.iter().map(|group| group.batch_tokens).collect(), groups, back_pass: None };
    let iteration = built(4).iteration_batch(&input);
    assert_eq!(iteration.padded_token_count, 8677);
    assert_eq!(padded_rows(&iteration.rank_batches), [8192, 384, 1, 100]);
    assert_eq!((iteration.rank_batches[2].request_count, iteration.rank_batches[2].decode_kv_lens()), (0, vec![1]));
    assert_eq!(iteration.rank_batches[1].prefill_chunk_pairs, [(8192, 384)]);

    // The busiest rank's 17 rows run on the 24-row graph, so every rank does.
    let sizes = [1, 2, 4, 8, 16, 24, 32];
    let small = [Some((0, 3)), Some((0, 17)), None, Some((0, 1))];
    let padded = verify(1, &sizes, prefills(small));
    assert_eq!(padded_rows(&padded), [24; 4]);
    assert_eq!(IterationBatch::from_rank_batches(padded.clone()).resolve_row_count(RowCountSource::PaddedTokens), 96);
    // Only scheduled tokens are routed, padded or not.
    assert_eq!(scheduled(&padded), [3, 17, 0, 1]);
    assert_eq!(scheduled(&verify(1, &[], prefills(small))), [3, 17, 0, 1]);
    // Past the largest graph every rank runs its own rows.
    assert_eq!(padded_rows(&verify(1, &sizes, prefills([Some((0, 3)), Some((0, 40)), None, Some((0, 1))]))), [3, 40, 1, 1]);

    // A one-token append beside 8-row verifies decodes, at no fewer keys than its 8 rows (from the agentx / mbt8192_c512 trace).
    let ranks = verify(8, &[], [(vec![(2, 1)], vec![100]), (vec![(0, 8)], vec![]), (vec![(500, 1)], vec![]), (vec![(0, 8)], vec![])]);
    assert_eq!(attention(&ranks[0]).decode_kv_lens(), [100, 8]);
    assert!(attention(&ranks[0]).prefill_chunk_pairs.is_empty());
    assert_eq!(attention(&ranks[2]).decode_kv_lens(), [501]);
    assert!(ranks.iter().flat_map(|rank| attention(rank).decode_kv_lens()).all(|context| context >= 8));
    let plain = verify(1, &[], [(vec![(2, 1)], vec![]), (vec![(0, 8)], vec![]), (vec![], vec![]), (vec![], vec![])]);
    assert_eq!(attention(&plain[0]).decode_kv_lens(), [3]);
}
