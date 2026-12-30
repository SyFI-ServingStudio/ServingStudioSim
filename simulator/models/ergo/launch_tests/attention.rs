//! The target attention choice must change cache capacity and every launch
//! that touches those pages, independently of projections and the draft.

use super::*;
use config::{DecodeKvSplits, ResidualLayout, TargetAttention};
use contract::kv_layout::{KvPrecision, PartStorage};
use serde_json::{json, Value};

pub(super) fn target(layout: ResidualLayout, draft_tokens: u32) -> UnisonErgoModel {
    built(TargetAttention::PagedFp8, None, layout, draft_tokens).unwrap()
}

fn built(
    attention: TargetAttention,
    decode_kv_splits: Option<DecodeKvSplits>,
    layout: ResidualLayout,
    draft_tokens: u32,
) -> Result<UnisonErgoModel, BuildError> {
    let model = load_target();
    let deployment = ErgoParallel {
        attention,
        decode_kv_splits,
        residual: layout,
        graphs: CudaGraphs::from_split_sizes(&[64, 256], &[4, 8], draft_tokens + 1),
        ..parallel(8, 1, draft_tokens)
    };
    let draft = (draft_tokens > 0).then(load_draft);
    build(
        "ergo".into(),
        &model,
        draft.as_ref(),
        deployment,
        &uniform_demand(&model),
        LayerFolding::AllIdentical,
        &PerfApiBridge::structure_only(),
    )
}

/// A folded layer group shares one slot. Compare every group, including
/// the first dense layer, and require both windowed and global attention.
fn inputs(model: &UnisonErgoModel, batch: &IterationBatch, kind: &str) -> Vec<(Value, Value)> {
    let program = model.forward_program();
    program
        .tree()
        .slots
        .iter()
        .zip(program.slot_launches(batch))
        .filter(|(slot, _)| slot.kind == kind)
        .filter_map(|(slot, launches)| {
            let calls = launches?;
            assert_eq!(calls.inputs.len(), 1);
            Some((
                slot.kernel_config.clone(),
                serde_json::to_value(&calls.inputs[0]).unwrap(),
            ))
        })
        .collect()
}

fn check_write(model: &UnisonErgoModel, batch: &IterationBatch, rows: u32) {
    let stores = inputs(model, batch, "fused_fp8_qkv_kv_cache");
    assert!(!stores.is_empty());
    for (config, input) in stores {
        assert_eq!(config["backends"], json!(["sglang"]));
        assert_eq!(config["dtype"], "bf16");
        assert_eq!(config["num_qo_heads"]["value"], 8);
        assert_eq!(config["num_kv_heads"]["value"], 1);
        assert_eq!(config["head_dim"]["value"], 128);
        assert_eq!(input["num_tokens"], rows);
    }
}

fn check_reads(
    model: &UnisonErgoModel,
    batch: &IterationBatch,
    kind: &str,
    global: Value,
    swa: Value,
    verify: Option<u32>,
) {
    let reads = inputs(model, batch, kind);
    let mut seen = [false; 2];
    for (config, input) in reads {
        let backend = if kind == "paged_attn_batch_decode" {
            "sglang_trtllm_gen_kv_splits_auto"
        } else {
            "sglang_trtllm_gen"
        };
        assert_eq!(config["backends"], json!([backend]));
        assert_eq!(config["q_dtype"], "fp8_e4m3");
        assert_eq!(config["kv_dtype"], "fp8_e4m3");
        assert_eq!(config["o_dtype"], "bf16");
        assert_eq!(config["q_len"], json!(verify));
        let window = config["sliding_window"].as_u64();
        match window {
            Some(512) => {
                assert_eq!(input, swa);
                seen[1] = true;
            }
            None => {
                assert_eq!(input, global);
                seen[0] = true;
            }
            other => panic!("unexpected window {other:?}"),
        }
    }
    assert_eq!(seen, [true, true]);
}

// Both kernels receive the same full sequence lengths. Only SWA sets the window mask.
fn check_decode(model: &UnisonErgoModel, batch: &IterationBatch, input: Value, width: Option<u32>) {
    check_reads(
        model,
        batch,
        "paged_attn_batch_decode",
        input.clone(),
        input,
        width,
    );
}

#[test]
fn paged_fp8_uses_one_store_and_no_prefix_dequantization_in_either_residual_layout() {
    for layout in [ResidualLayout::SequenceParallel, ResidualLayout::Replicated] {
        let model = target(layout, 8);
        let kv = &model.kv_cache_layout;
        assert_eq!(kv.engine.block_tokens, Some(64));
        assert_eq!(kv.engine.fixed_device_bytes, (4096 + 12288) * 64 * 8);
        assert_eq!(kv.parts[0].per_gpu_bytes_per_entry(), 4096.);
        assert_eq!(kv.parts[1].per_gpu_bytes_per_entry(), 12288.);
        assert_eq!(kv.parts[1].precision, KvPrecision::FP8_E4M3);
        assert_eq!(kv.parts[2].precision, KvPrecision::BF16);
        assert_eq!(kv.parts[2].overhead.stored_in, PartStorage::OwnPool);
        for slot in &model.forward_program().tree().slots {
            assert_ne!(slot.kind, "kv_cache_append");
            if slot.kind == "fused_fp8_qkv_kv_cache" {
                assert!(slot.name.ends_with(".kv_append"));
            }
            assert!(
                !slot.name.ends_with("prefill_kv_dequant")
                    && !slot.name.contains("attn_decode_tier")
            );
        }

        // A one-row extend with a cached prefix is still a context call.
        let mixed = model
            .rules
            .speculative(&step(vec![(1024, 15), (90, 1)], vec![1024, 256]))
            .unwrap();
        check_write(&model, &mixed, 64);
        check_reads(
            &model,
            &mixed,
            "paged_attn_batch_prefill",
            json!({"requests":[[1024,15],[90,1]]}),
            json!({"requests":[[511,15],[90,1]]}),
            None,
        );
        check_decode(
            &model,
            &mixed,
            json!({"batch_size":2, "max_kv_len":1024, "total_kv_len":1280}),
            Some(9),
        );
    }
}

#[test]
fn verify_pads_requests_but_an_extend_of_the_same_width_uses_the_token_graph() {
    let model = target(ResidualLayout::Replicated, 8);
    let extend = model
        .rules
        .speculative(&step(vec![(4096, 9)], vec![]))
        .unwrap();
    check_write(&model, &extend, 64);
    assert!(inputs(&model, &extend, "paged_attn_batch_decode").is_empty());
    check_reads(
        &model,
        &extend,
        "paged_attn_batch_prefill",
        json!({"requests":[[4096,9]]}),
        json!({"requests":[[511,9]]}),
        None,
    );

    let verify = model
        .rules
        .speculative(&step(vec![], vec![1024; 7]))
        .unwrap();
    check_write(&model, &verify, 72);
    assert!(inputs(&model, &verify, "paged_attn_batch_prefill").is_empty());
    check_decode(
        &model,
        &verify,
        json!({"batch_size":8, "max_kv_len":1024, "total_kv_len":7177}),
        Some(9),
    );
}

#[test]
fn clipped_verify_only_approximates_the_attention_query_width() {
    let model = target(ResidualLayout::SequenceParallel, 8);
    let mut input = step(vec![], vec![(1 << 20) - 1]);
    let group = &mut input.groups[0];
    group.decode_requests[0].query_len = 2;
    group.decode_tokens = 2;
    group.batch_tokens = 2;
    let batch = model.rules.speculative(&input).unwrap();
    let decode = batch
        .step(BatchStep::Rank(0))
        .step(BatchStep::Named(batch::DECODE_MAIN));
    assert_eq!(decode.decode_row_count(), 2);
    assert_eq!(decode.token_count, 2);
    // The worker ran two rows and the piecewise graph pads to 64.
    // The fixed-width generation kernel still prices the nine-row query.
    check_write(&model, &batch, 64);
    check_decode(
        &model,
        &batch,
        json!({"batch_size":1, "max_kv_len":1048575, "total_kv_len":1048575}),
        Some(9),
    );
}

#[test]
fn ordinary_decode_uses_one_query_per_request_and_no_draft_pool() {
    let model = target(ResidualLayout::SequenceParallel, 0);
    assert_eq!(model.kv_cache_layout.parts.len(), 2);
    let batch = model
        .rules
        .iterwise(&UnifiedArchInput {
            groups: vec![contract::ArchGroupInput {
                batch_tokens: 4,
                prefill_tokens: 0,
                decode_tokens: 4,
                total_kv_len: 4096,
                prefill_chunk_pairs: vec![],
                decode_kv_lens: vec![1024; 4],
            }],
            ..Default::default()
        })
        .unwrap();
    check_write(&model, &batch, 4);
    check_decode(
        &model,
        &batch,
        json!({"batch_size":4, "max_kv_len":1024, "total_kv_len":4096}),
        None,
    );
}

/// The split count picks the measured decode call of every target layer, and only `paged_fp8` has it.
#[test]
fn decode_kv_splits_select_the_paged_fp8_decode_rows() {
    let backends = |splits| {
        let model = built(TargetAttention::PagedFp8, splits, ResidualLayout::Replicated, 8).unwrap();
        let slots = &model.forward_program().tree().slots;
        let decodes = slots.iter().filter(|slot| slot.kind == "paged_attn_batch_decode");
        let backends: Vec<_> = decodes.map(|slot| slot.kernel_config["backends"].clone()).collect();
        assert!(backends.len() >= 2 && backends.iter().all(|backend| *backend == backends[0]), "{backends:?}");
        backends[0].clone()
    };
    assert_eq!(backends(Some(DecodeKvSplits::FlashinferCount)), json!(["sglang_trtllm_gen_kv_splits_auto"]));
    assert_eq!(backends(Some(DecodeKvSplits::RaisedTo32)), json!(["sglang_trtllm_gen_kv_splits32"]));
    assert_eq!(backends(None), backends(Some(DecodeKvSplits::FlashinferCount)));
    for splits in [DecodeKvSplits::FlashinferCount, DecodeKvSplits::RaisedTo32] {
        let refused = built(TargetAttention::MixedKv, Some(splits), ResidualLayout::SequenceParallel, 8).err().unwrap().to_string();
        assert!(refused.contains("decode_kv_splits"), "{refused}");
    }
}

/// Decoding 8 requests of 9 rows, 8 query heads and one KV head per rank. The first and the sliding-window MoE layers rotate q and k, the global ones do not.
#[test]
fn paged_fp8_normalizes_query_and_key_apart_and_rotates_only_windowed_layers() {
    for layout in [ResidualLayout::SequenceParallel, ResidualLayout::Replicated] {
        let model = target(layout, 8);
        let batch = model.rules.speculative(&step(vec![], vec![1024; 8])).unwrap();
        let program = model.forward_program();
        let slots: Vec<_> = program.tree().slots.iter().zip(program.slot_launches(&batch)).filter(|(slot, _)| !slot.name.contains("draft")).collect();
        let launched = |name: &str, field: &str| -> Vec<Value> {
            let of_name = slots.iter().filter(|(slot, _)| slot.name.ends_with(&format!(".{name}")));
            of_name.flat_map(|(_, launches)| launches.as_ref().unwrap().inputs.iter().map(|input| serde_json::to_value(input).unwrap()[field].clone())).collect()
        };
        assert!(!launched("q_copy", "num_tokens").is_empty());
        for (name, field, rows) in [("q_copy", "num_tokens", 72), ("k_copy", "num_tokens", 72), ("q_norm", "m", 72 * 8), ("k_norm", "m", 72), ("qk_rope", "num_tokens", 72)] {
            assert!(launched(name, field).iter().all(|value| *value == json!(rows)), "{name}: {:?}", launched(name, field));
        }
        assert!(launched("qk_norm_rope", "num_tokens").is_empty());
        let backends = |name: &str| &slots.iter().find(|(slot, _)| slot.name.ends_with(name)).unwrap().0.kernel_config["backends"];
        assert_eq!((backends(".k_copy"), backends(".k_norm")), (&json!(["torch_strided_copy_vllm"]), &json!(["sglang_triton"])));
        // Three groups of alike layers: the first, the windowed and the global MoE layers.
        assert_eq!((launched("q_norm", "m").len(), launched("qk_rope", "num_tokens").len()), (3, 2));
    }
}
