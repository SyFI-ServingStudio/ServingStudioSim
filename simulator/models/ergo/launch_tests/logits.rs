//! `logits_exchange`: how the target's and the draft's logits reach the ranks that sample them. It changes nothing else.

use super::*;
use config::{AllReduceKernels, ResidualLayout, TargetAttention};
use model_shared::logits_exchange::LogitsExchange::{self, GatherOnEveryRank, TradeForRequests};

const VOCAB: u64 = 262_144;

fn model(residual: ResidualLayout, attention: TargetAttention, logits_exchange: LogitsExchange) -> UnisonErgoModel {
    let deployment = ErgoParallel {
        residual,
        attention,
        logits_exchange,
        graphs: CudaGraphs::from_split_sizes(&[], &[8, 16], 9),
        all_reduce: AllReduceKernels::SglangCommunicator,
        ..parallel(8, 1, 8)
    };
    build("ergo".into(), &load_target(), Some(&load_draft()), deployment, &uniform_demand(&load_target()), LayerFolding::AllIdentical, &PerfApiBridge::structure_only()).unwrap()
}

fn is_sampling(name: &str) -> bool {
    !name.starts_with("draft.layers") && ["logits", "lm_head", "argmax", "batch_sharded", "markov"].iter().any(|part| name.contains(part))
}

/// (call, backends, L1 input) of every launch of a step.
fn launches(model: &UnisonErgoModel, input: SpeculativeArchInput) -> Vec<(String, serde_json::Value, serde_json::Value)> {
    let program = model.forward_program();
    let launches = program.slot_launches(&model.rules.speculative(&input).unwrap());
    program.tree().slots.iter().zip(launches)
        .filter_map(|(slot, launches)| Some((slot.name.trim_start_matches("ergo.").to_string(), slot.kernel_config["backends"].clone(), serde_json::to_value(launches?.inputs).unwrap())))
        .collect()
}

/// (call, size) of the launches from the LM heads to the tokens.
fn sampling(model: &UnisonErgoModel, input: SpeculativeArchInput) -> Vec<(String, u64)> {
    launches(model, input).into_iter().filter(|launch| is_sampling(&launch.0)).map(|(name, _, inputs)| {
        let size = ["num_tokens", "m", "message_size_bytes", "bytes_per_peer"].iter().find_map(|key| inputs[0][*key].as_u64()).unwrap();
        (name, size)
    }).collect()
}

fn named(calls: &[(&str, u64)]) -> Vec<(String, u64)> {
    calls.iter().map(|&(name, size)| (name.to_string(), size)).collect()
}

/// 11 requests run as 16. The gather is in the target's graph, so it moves 144 fp32 rows; the draft moves its 88 bf16 rows.
#[test]
fn every_rank_gets_and_samples_every_row() {
    let model = model(ResidualLayout::Replicated, TargetAttention::PagedFp8, GatherOnEveryRank);
    assert_eq!(sampling(&model, step(vec![], vec![128; 11])), named(&[
        ("lm_head", 144),
        ("logits_all_gather", 144 * VOCAB / 8 * 4),
        ("logits_layout_copy", 144 * VOCAB * 4 / 16_384),
        ("greedy_argmax", 99),
        ("draft.lm_head", 88),
        ("draft.logits_all_gather", 88 * VOCAB / 8 * 2),
        ("draft.logits_layout_copy", 88 * VOCAB * 2 / 16_384),
        ("draft.markov.markov_w1_gather", 11),
        ("draft.markov.markov_w2", 11),
        ("draft.markov.biased_argmax", 11),
    ]));
    // A prefill needs one row. It is contiguous after the gather: no copy.
    assert_eq!(sampling(&model, step(vec![(0, 257)], vec![]))[..3], named(&[("lm_head", 1), ("logits_all_gather", VOCAB / 8 * 4), ("greedy_argmax", 1)]));
}

#[test]
fn each_rank_gets_and_samples_its_requests() {
    let model = model(ResidualLayout::Replicated, TargetAttention::PagedFp8, TradeForRequests);
    assert_eq!(sampling(&model, step(vec![], vec![128; 11])), named(&[
        ("lm_head", 99),
        ("batch_sharded_all_to_all", 99 * VOCAB / 8 * 2 / 2),
        ("batch_sharded_sample", 18),
        ("batch_sharded_gather", 2),
        ("draft.lm_head", 88),
        ("draft.logits_all_to_all", 88 * VOCAB / 8 * 2 / 2),
        ("draft.markov.markov_w1_gather", 2),
        ("draft.markov.markov_w2", 2),
        ("draft.markov.bias_add", 2),
        ("draft.markov.greedy_argmax", 2),
    ]));
}

/// With the attention fixed, the exchange leaves every other launch alone; with the exchange fixed, the attention leaves sampling alone.
#[test]
fn the_exchange_and_the_attention_are_independent() {
    let deployments = [(ResidualLayout::SequenceParallel, TargetAttention::MixedKv), (ResidualLayout::Replicated, TargetAttention::PagedFp8)];
    for input in [step(vec![], vec![128; 11]), step(vec![(0, 257)], vec![]), step(vec![(0, 40)], vec![128; 4])] {
        for (residual, attention) in deployments {
            let others = |exchange| launches(&model(residual, attention, exchange), input.clone()).into_iter().filter(|launch| !is_sampling(&launch.0)).collect::<Vec<_>>();
            assert_eq!(others(TradeForRequests), others(GatherOnEveryRank));
        }
        for exchange in [TradeForRequests, GatherOnEveryRank] {
            let [vllm, sglang] = deployments.map(|(residual, attention)| sampling(&model(residual, attention, exchange), input.clone()));
            assert_eq!(vllm, sglang);
        }
    }
}

/// The gathers run on NCCL whatever the TP all-reduces run on.
#[test]
fn the_gathers_run_on_nccl() {
    let model = model(ResidualLayout::Replicated, TargetAttention::PagedFp8, GatherOnEveryRank);
    let gathers: Vec<_> = launches(&model, step(vec![], vec![128; 11])).into_iter().filter(|launch| launch.0.ends_with("logits_all_gather")).map(|launch| launch.1).collect();
    assert_eq!(gathers, [serde_json::json!(["nccl"]), serde_json::json!(["nccl"])]);
}
