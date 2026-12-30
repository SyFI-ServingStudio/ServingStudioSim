//! `expert_exchange: in_moe_kernel`: which launches replace the fused experts and their all-reduces, and on how many rows.

use super::*;
use config::{AllReduceKernels, ExpertExchange, ResidualLayout, TargetAttention};

fn deployment(residual: ResidualLayout, exchange: Option<ExpertExchange>, max_batch_tokens: u32) -> ErgoParallel {
    ErgoParallel {
        residual,
        expert_exchange: exchange,
        attention: TargetAttention::PagedFp8,
        max_batch_tokens,
        graphs: CudaGraphs::from_split_sizes(&[], &[4, 8], 9),
        backends: ErgoBackends::with_all_reduce(AllReduceKernels::SglangCommunicator),
        ..parallel(8, 1, 8)
    }
}

fn built(deployment: ErgoParallel) -> Result<UnisonErgoModel, BuildError> {
    build("ergo".into(), &load_target(), Some(&load_draft()), deployment, &uniform_demand(&load_target()), LayerFolding::AllIdentical, &PerfApiBridge::structure_only())
}

/// (call, kind, rows of each launch) of the target's slots that launch, the first of each name.
fn launched(model: &UnisonErgoModel, input: SpeculativeArchInput) -> Vec<(String, String, Vec<u64>)> {
    let program = model.forward_program();
    let mut calls: Vec<(String, String, Vec<u64>)> = Vec::new();
    for (slot, launches) in program.tree().slots.iter().zip(program.slot_launches(&model.rules.speculative(&input).unwrap())) {
        let (name, Some(launches)) = (slot.name.trim_start_matches("ergo.").to_string(), launches) else { continue };
        if name.starts_with("draft.") || calls.iter().any(|(seen, ..)| *seen == name) {
            continue;
        }
        let rows = launches.inputs.iter().map(|input| {
            let input = serde_json::to_value(input).unwrap();
            ["num_tokens", "m", "message_size_bytes", "batch_size"].iter().find_map(|key| input[*key].as_u64()).unwrap_or(0)
        }).collect();
        calls.push((name, slot.kind.clone(), rows));
    }
    calls
}

fn rows_of<'a>(calls: &'a [(String, String, Vec<u64>)], name: &str) -> &'a [u64] {
    calls.iter().find(|call| call.0 == name).map_or(&[], |call| &call.2)
}

/// 1000 rows: each rank routes 125 of them, and the shared expert sees all.
#[test]
fn one_kernel_exchanges_the_experts_and_only_the_shared_expert_is_reduced() {
    let model = built(deployment(ResidualLayout::Replicated, Some(ExpertExchange::InMoeKernel), 8192)).unwrap();
    let calls = launched(&model, step(vec![(0, 1000)], vec![]));
    for name in ["router", "topk", "moe_input_mxfp8", "mega_moe"] {
        assert_eq!(rows_of(&calls, name), [125], "{name}");
    }
    for name in ["shared_up", "shared_relu2", "shared_down", "shared_out_norm"] {
        assert_eq!(rows_of(&calls, name), [1000], "{name}");
    }
    let message = 1000 * 2 * u64::from(load_target().hidden_size);
    let reductions: Vec<_> = calls.iter().filter(|call| call.1.starts_with("all_reduce") && call.0 != "batch_sharded_all_to_all").map(|call| (call.0.as_str(), call.2.clone())).collect();
    assert_eq!(reductions, [("embed_ar", vec![message]), ("wo_ar", vec![message]), ("down_ar", vec![message]), ("shared_ar", vec![message])]);

    let config = |name: &str| &model.forward_program().tree().slots.iter().find(|slot| slot.name == format!("ergo.{name}")).unwrap().kernel_config;
    let moe = config("mega_moe");
    assert_eq!(moe["backends"], serde_json::json!(["deepgemm_gathered_output"]));
    assert_eq!((moe["num_shared_experts"].as_u64(), moe["shared_intermediate_size"]["value"].as_u64(), moe["max_tokens_per_rank"].as_u64()), (Some(0), Some(0), Some(1024)));
    assert_eq!(config("shared_ar")["backends"], serde_json::json!(["sglang_communicator"]));
    assert_eq!(config("batch_sharded_all_to_all")["backends"], serde_json::json!(["nccl"]));
}

/// 7 requests of 9 rows run as 8. The router and the shared expert see the padding, the expert kernel is priced for its real rows.
#[test]
fn the_expert_kernel_is_priced_for_real_rows() {
    let model = built(deployment(ResidualLayout::Replicated, Some(ExpertExchange::InMoeKernel), 8192)).unwrap();
    let calls = launched(&model, step(vec![], vec![128; 7]));
    assert_eq!((rows_of(&calls, "mega_moe"), rows_of(&calls, "router"), rows_of(&calls, "shared_up")), (&[8][..], &[9][..], &[72][..]));
}

/// The kernel's buffer holds 1,920 rows per rank. A deployment whose steps fit has no copy slot at all.
#[test]
fn a_step_above_the_buffer_runs_two_launches_and_copies_their_output() {
    let model = built(deployment(ResidualLayout::Replicated, Some(ExpertExchange::InMoeKernel), 16_384)).unwrap();
    let calls = launched(&model, step(vec![(0, 16_384)], vec![]));
    assert_eq!((rows_of(&calls, "mega_moe"), rows_of(&calls, "gathered_copy"), rows_of(&calls, "router")), (&[1920, 128][..], &[16_384][..], &[2048][..]));
    let copy = model.forward_program().tree().slots.iter().find(|slot| slot.name.ends_with("gathered_copy")).unwrap();
    assert_eq!(copy.kernel_config["backends"], serde_json::json!(["torch_strided_copy_vllm"]));
    let calls = launched(&model, step(vec![(0, 15_360)], vec![]));
    assert_eq!((rows_of(&calls, "mega_moe"), rows_of(&calls, "gathered_copy")), (&[1920][..], &[][..]));

    let model = built(deployment(ResidualLayout::Replicated, Some(ExpertExchange::InMoeKernel), 15_360)).unwrap();
    assert!(model.forward_program().tree().slots.iter().all(|slot| !slot.name.ends_with("gathered_copy")));
}

/// The default of a replicated residual, written out or not, is one model.
#[test]
fn the_choice_belongs_to_the_replicated_residual() {
    let slots = |exchange| {
        let model = built(deployment(ResidualLayout::Replicated, exchange, 8192)).unwrap();
        model.forward_program().tree().slots.iter().map(|slot| format!("{} {} {}", slot.name, slot.kind, slot.kernel_config)).collect::<Vec<_>>()
    };
    assert_eq!(slots(None), slots(Some(ExpertExchange::AllReduceAfterExperts)));
    for exchange in [ExpertExchange::AllReduceAfterExperts, ExpertExchange::InMoeKernel] {
        let refused = built(deployment(ResidualLayout::SequenceParallel, Some(exchange), 8192)).err().unwrap().to_string();
        assert!(refused.contains("expert_exchange"), "{refused}");
        let one_rank = ErgoParallel { tp_size: 1, ..deployment(ResidualLayout::Replicated, Some(exchange), 8192) };
        assert!(built(one_rank).err().unwrap().to_string().contains("expert_exchange"));
    }
}
