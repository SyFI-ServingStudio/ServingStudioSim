//! What the TP deployment caches, the shapes one rank runs and the small launches of a DSA layer, against the checkpoint, the
//! engine's log and hand counts. Nothing here compares with another implementation.

use std::path::Path;

use crate::contract::kv_layout::{KvCacheLayout, KvCachePart};
use crate::contract::{ArchGroupInput, IterwiseUnifiedModel, UnifiedArchInput};
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::routing::RoutingDistribution;
use crate::timing::PerfApiBridge;
use crate::unison::compile::LayerFolding;
use crate::unison::config_constants::ConfigConstants;
use crate::unison::model::glm53_flash_config::{Glm53FlashModelCfg, Glm53FlashVllmParallel};

use super::model::{build, graph_batch, UnisonGlm53FlashTpModel};

/// Eager, no graph padding.
fn built(tp_size: u16) -> UnisonGlm53FlashTpModel {
    let model = Glm53FlashModelCfg::from_json(&Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config/glm53_flash.json")).unwrap();
    let parallel = Glm53FlashVllmParallel {
        tp_size,
        enable_expert_parallel: true,
        max_model_len: 8192,
        gpu_name: "NVIDIA B200".into(),
        cudagraph_capture_sizes: Vec::new(),
        kernel_path: Default::default(),
    };
    let demand = ExpertDemand::popularity(&RoutingDistribution::uniform(288), 42);
    build("unified".into(), &model, &parallel, &demand, &ConfigConstants::default(), LayerFolding::AllIdentical, &PerfApiBridge::structure_only()).unwrap()
}

fn state_part(layout: &KvCacheLayout, name: &str) -> KvCachePart {
    layout
        .parts
        .iter()
        .find(|part| part.name == name)
        .unwrap_or_else(|| panic!("no {name} part"))
        .clone()
}

#[test]
fn eight_ranks_keep_whole_model_state() {
    let ep8 = built(8);
    // Every rank keeps the whole MLA latent, so per-token bytes scale with
    // TP; the KDA heads split, so the per-request state only changes by
    // its padding to the hybrid block.
    let kv_layout = ep8.kv_cache_layout();
    assert_eq!(kv_layout.per_token_bytes(), 8 * 11 * (512 + 33));
    // Half the KDA heads per rank: a 1152-token hybrid block (9 x 128).
    assert_eq!(kv_layout.engine.block_tokens, Some(1152));
    let block_bytes = 1152 * 8 * 11 * (512 + 33);
    assert_eq!(
        state_part(&kv_layout, "kda")
            .overhead
            .padded_bytes_per_entry,
        Some(4 * block_bytes)
    );
    assert_eq!((ep8.gpus_per_replica(), ep8.num_attn_shards()), (8, 8));
}

#[test]
fn kv_cache_layout_follows_vllms_hybrid_groups() {
    let model = built(4);
    let layout = model.kv_cache_layout();
    assert_eq!(layout.per_token_bytes(), 4 * 11 * (512 + 33));
    assert_eq!(layout.engine.block_tokens, Some(2176));
    // The true state is (1 << 20) + 6144 * 3 * 2 bytes per rank and layer;
    // vLLM pads it to one 2176-token MLA page, 2.64% more.
    let true_state = (1u64 << 20) + 6144 * 3 * 2;
    let padding = (2176 * 512) as f64 / true_state as f64 - 1.0;
    assert!((padding - 0.0264).abs() < 5e-5, "{padding}");
    // The 34 KDA layers deal over ceil(34 / 11) = 4 groups, one block each,
    // and a block spans the 11 DSA layers' latent and index pages.
    let block_bytes = 2176 * 4 * 11 * (512 + 33);
    let kda = state_part(&layout, "kda");
    assert_eq!(kda.bytes_per_entry, 4 * 34 * true_state);
    assert_eq!(kda.overhead.padded_bytes_per_entry, Some(4 * block_bytes));
    let tail = state_part(&layout, "kpool_tail");
    assert_eq!(tail.overhead.padded_bytes_per_entry, Some(block_bytes));
    assert!(!tail.prefix_reusable);
    assert_eq!(layout.engine.fixed_device_bytes, block_bytes);
    assert_eq!((model.gpus_per_replica(), model.num_attn_shards()), (4, 4));
}

/// The fork's "Maximum concurrency for N tokens per request" at TP4 with
/// prefix caching on, so the KDA state runs in align mode (the estimate
/// counts one more state block per request).
#[test]
fn kv_cache_layout_reproduces_vllms_logged_concurrency() {
    use crate::worker::kv::{KvAccounting, KvAccountingOptions};
    let layout = built(4).kv_cache_layout();
    for (gib_per_rank, max_model_len, max_batch_tokens, logged) in [
        (64.11, 8192, 2048, 405.85),
        (58.42, 524_288, 2048, 19.23),
        (63.9, 131_072, 8192, 75.13),
        (6_871_947_673.0 / f64::from(1u32 << 30), 65_536, 2048, 13.15),
        (5_315_022_028.0 / f64::from(1u32 << 30), 262_144, 2048, 3.13),
    ] {
        let options = KvAccountingOptions {
            max_in_flight_tokens: Some(2 * max_batch_tokens),
            prefix_caching: true,
            ..Default::default()
        };
        let budget = (gib_per_rank * f64::from(1u32 << 30)) as u64 * 4;
        let accounting = KvAccounting::resolve(&layout, options, budget).unwrap();
        let concurrency = accounting.concurrency_at(max_model_len);
        assert!(
            (concurrency / logged - 1.0).abs() < 0.005,
            "{gib_per_rank} GiB at {max_model_len}: {concurrency} vs {logged}"
        );
    }
}

/// The one config every slot whose name ends in `.{call}` runs with.
fn kernel_config(model: &UnisonGlm53FlashTpModel, call: &str) -> serde_json::Value {
    let suffix = format!(".{call}");
    let mut configs = model.forward_program().tree().slots.iter().filter(|slot| slot.name.ends_with(&suffix)).map(|slot| slot.kernel_config.clone());
    let first = configs.next().unwrap_or_else(|| panic!("no slot {call}"));
    assert!(configs.all(|config| config == first), "{call} runs with several configs");
    first
}

/// One rank's kernels at TP4, from the checkpoint's `config.json` (hidden 4096, 64 heads, q_lora 1536, kv_lora 512, qk_nope 256,
/// v 256, dense FFN 12288, expert 2048, 32 index heads x 128, 64 KDA heads x 128). Heads and FFN widths are cut over the 4 ranks;
/// the MLA latent and the indexer are whole on every rank.
#[test]
fn tp4_shapes_match_the_checkpoint() {
    let model = built(4);
    // A dimension is a number, or a formula with its value.
    let field = |call: &str, name: &str| {
        let value = kernel_config(&model, call)[name].clone();
        value.get("value").cloned().unwrap_or(value)
    };
    for (call, n, k) in [
        ("dense_ffn.gate_up", 6144, 4096),
        ("dense_ffn.down", 4096, 3072),
        ("moe.shared_expert.gate_up", 1024, 4096),
        ("moe.shared_expert.down", 4096, 512),
        ("dsa.fused_qkv_a", 2048, 4096),
        ("dsa.q_b_proj", 4096, 1536),
        ("dsa.o_proj", 4096, 4096),
        ("dsa.q_absorb", 512, 256),
        ("dsa.v_up", 256, 512),
        ("dsa.indexer.wq_b", 4096, 1536),
        ("dsa.indexer.wk_weights", 160, 4096),
        ("dsa.indexer.kpool_gate_score", 128, 4096),
        ("dsa.indexer.head_weights", 32, 4096),
        ("kda.in_proj", 6416, 4096),
        ("kda.f_b_proj", 2048, 128),
        ("kda.o_proj", 4096, 2048),
    ] {
        assert_eq!((field(call, "n"), field(call, "k")), (n.into(), k.into()), "{call}");
    }
    assert_eq!(field("dense_ffn.down_input_quant", "hidden_size"), 3072);
    assert_eq!(field("moe.shared_expert.gate_up_input_quant", "scale_format"), "ue8m0_packed_int32");
    assert_eq!(field("dsa.indexer.head_weights", "input_dtype"), "fp32");
    assert_eq!(field("dsa.indexer.topk_decode", "top_k"), 512);
    for rows in ["prefill", "decode"] {
        // sqrt(qk_nope)
        assert_eq!(field(&format!("dsa.sparse_mla.{rows}"), "softmax_scale_denominator"), 16);
    }
    // 512 pools x 4 tokens + 3 tail tokens, int32.
    for call in ["dsa.indexer.expand_pools", "dsa.indexer.prefill_expand_pools"] {
        assert_eq!(field(call, "output_bytes_per_token"), 4 * 2051, "{call}");
    }
    for call in ["kda.short_conv.prefill", "kda.short_conv.decode"] {
        assert_eq!(field(call, "channels"), 6144, "{call}");
    }
    // The state bytes, (1 << 20) + 6144 * 3 * 2 a rank and layer, are in `kv_cache_layout_follows_vllms_hybrid_groups`.
}

fn group(prefill_chunk_pairs: Vec<(u32, u32)>, decode_kv_lens: Vec<u32>) -> UnifiedArchInput {
    let prefill_tokens: u32 = prefill_chunk_pairs.iter().map(|&(_, appended)| appended).sum();
    let decode_tokens = decode_kv_lens.len() as u32;
    let batch_tokens = prefill_tokens + decode_tokens;
    UnifiedArchInput {
        groups: vec![ArchGroupInput { batch_tokens, prefill_tokens, decode_tokens, prefill_chunk_pairs, decode_kv_lens, total_kv_len: 0 }],
        redistributed_prefix_tokens: Vec::new(),
        back_pass: None,
        tokens_per_source_rank: vec![batch_tokens],
    }
}

/// The eager torch launches of a DSA layer on the fork's three host-side paths (vLLM `common/attention.py`,
/// `nvidia/sparse_indexer.py`, `common/sparse_indexer.py`): which run, how often, and over how many rows.
#[test]
fn glue_launches_follow_the_fork() {
    let model = built(4);
    let program = model.forward_program();
    let run = |prefills: Vec<(u32, u32)>, decodes: Vec<u32>| {
        let launches = program.slot_launches(&graph_batch(&group(prefills, decodes), &[]));
        let mut listed: Vec<(String, u32, u64)> = program.tree().slots.iter().zip(launches)
            .filter_map(|(slot, launches)| {
                let call = slot.name.rsplit_once("dsa.")?.1.to_string();
                let launches = launches.filter(|_| call.contains("glue."))?;
                let rows = launches.inputs.iter().map(|input| serde_json::to_value(input).unwrap()["num_tokens"].as_u64().unwrap()).sum();
                (rows > 0).then_some((call, launches.repeat, rows))
            })
            .collect();
        listed.sort();
        listed
    };
    let sorted = |launches: Vec<(&str, u32, u64)>| {
        let mut launches: Vec<_> = launches.into_iter().map(|(call, repeat, rows)| (call.to_string(), repeat, rows)).collect();
        launches.sort();
        launches
    };
    let pool_write = |rows: u64| [
        ("prefill_glue.row_arange", 1, rows),
        ("prefill_glue.pool_mask_compares", 2, rows),
        ("prefill_glue.pool_mask_and", 1, rows / 4),
        ("prefill_glue.pool_offsets_arange", 1, 4),
        ("prefill_glue.pool_first_row", 2, rows),
        ("prefill_glue.pool_rows", 1, rows),
    ];

    // A prompt past index_topk (2048): the indexer scores its 4096 rows over 1024 pools, and both decodes.
    let mut expected = vec![
        ("glue.hidden_fp32_cast", 1, 4098),
        ("glue.topk_buffer_fill", 1, 4098),
        ("prefill_glue.pool_key_gather", 1, 1024),
        ("prefill_glue.row_pool_counts", 1, 4096),
        ("prefill_glue.row_starts", 1, 4096),
        ("prefill_glue.pool_ids_to_int64", 1, 4096),
        ("prefill_glue.positions_to_int32", 1, 4096),
        ("prefill_glue.seq_lens_plus_one", 1, 4096),
        ("prefill_glue.topk_buffer_copy", 1, 4096),
        ("glue.positions_to_int32", 2, 2),
        ("glue.pool_ids_to_int64", 1, 2),
        ("glue.seq_lens_plus_one", 1, 2),
        ("glue.topk_buffer_copy", 1, 2),
    ];
    expected.extend(pool_write(4096));
    assert_eq!(run(vec![(0, 4096)], vec![4000, 5000]), sorted(expected));

    // A short prompt attends every token: the host writes the causal indices.
    let mut expected = vec![
        ("glue.hidden_fp32_cast", 1, 1000),
        ("glue.topk_buffer_fill", 1, 1000),
        ("prefill_glue.short_positions_to_int32", 1, 1000),
        ("prefill_glue.short_causal_fill", 4, 1000),
    ];
    expected.extend(pool_write(1000));
    assert_eq!(run(vec![(0, 1000)], vec![]), sorted(expected));

    // Short decodes outside a full graph replay.
    assert_eq!(run(vec![], vec![1000, 2000]), sorted(vec![
        ("glue.hidden_fp32_cast", 1, 2),
        ("glue.topk_buffer_fill", 1, 2),
        ("glue.positions_to_int32", 2, 2),
        ("glue.short_decode_causal_fill", 4, 2),
    ]));
}
