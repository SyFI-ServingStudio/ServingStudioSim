//! [`crate::programs::tensor_parallel::program_tests`] for the all-to-all deployment on H200.

use serde_json::{json, Value};

use engine::timing::routing::RoutingDistribution;
use engine::timing::{BuildError, PerfApiBridge};
use engine::unison::compile::LayerFolding;
use model_testing::test_support::{config_file, config_values};
use engine::model::iterwise::UnisonIterwiseModel;

use crate::programs::all_to_all;
use crate::programs::all_to_all::rules::Glm52VllmDsaMoeParallel;
use crate::config::{Glm52ModelCfg, Glm52MtpMode};
use crate::programs::tensor_parallel::program_tests::{call_configs, gemm_shape, launches};

fn unison(ep_size: u16, nvl_num_gpu: u16, num_experts: u32, fp8: bool, mtp_mode: Glm52MtpMode) -> Result<UnisonIterwiseModel, BuildError> {
    let model = Glm52ModelCfg::from_json(&config_file(if fp8 { "glm52_fp8.json" } else { "glm52.json" })).unwrap();
    let parallel = Glm52VllmDsaMoeParallel { ep_size, nvl_num_gpu, gpu_name: "NVIDIA H200".to_string() };
    all_to_all::build("glm".to_string(), &model, &parallel, &RoutingDistribution::uniform(num_experts), fp8, mtp_mode, LayerFolding::AllIdentical, &PerfApiBridge::structure_only())
}

#[test]
fn refuses_groups_that_do_not_split_the_experts() {
    assert!(unison(8, 8, 256, false, Glm52MtpMode::Off).is_ok());
    // 7 ranks do not divide 256 experts, nodes of 3 do not divide 8 ranks, and the checkpoint routes over 256 experts, not 128.
    for (ep_size, nvl_num_gpu, num_experts) in [(0, 1, 256), (7, 1, 256), (8, 3, 256), (8, 8, 128)] {
        assert!(unison(ep_size, nvl_num_gpu, num_experts, false, Glm52MtpMode::Off).is_err(), "ep{ep_size} nvl{nvl_num_gpu} {num_experts} experts");
    }
}

/// vLLM's kernels on the FP8 checkpoint, counted with nsys: 411 launches of `scale_1x128_kernel<bf16, fp8_e4m3, float>` on each rank
/// in an iteration. The routed experts quantize in blocks, twice in each of the 75 sparse layers.
#[test]
fn fp8_checkpoint_launches_match_the_nsys_census() {
    let (fp8, bf16) = (unison(8, 8, 256, true, Glm52MtpMode::Off).unwrap(), unison(8, 8, 256, false, Glm52MtpMode::Off).unwrap());
    let count = |model: &UnisonIterwiseModel, kind: &str| launches(model.forward.tree(), |slot_kind, _| slot_kind == kind);
    for (kind, per_rank) in [("fp8_per_token_group_quant", 411), ("fp8_block_quant", 75 * 2)] {
        assert_eq!((count(&fp8, kind), count(&bf16, kind)), (8 * per_rank, 0), "{kind}");
    }
    // `lm_head` is in the checkpoint's `modules_to_not_convert`; under DP attention each rank has the whole vocabulary.
    let heads = call_configs(fp8.forward.tree(), "lm_head");
    assert_eq!(heads.len(), 1);
    assert_eq!((&heads[0]["dtype"], gemm_shape(fp8.forward.tree(), "lm_head")), (&json!("bf16"), (154_880, 6144)));
    assert_eq!(launches(fp8.forward.tree(), |kind, config| kind == "single_gemm" && config["n"] == 154_880), 8);
    // The experts quantize after the exchange: 6144 bf16 values travel with either checkpoint.
    let exchange = |model: &UnisonIterwiseModel| -> Vec<Value> {
        model.forward.tree().slots.iter().filter(|slot| slot.kind == "moe_alltoall").map(|slot| config_values(&slot.kernel_config)).collect()
    };
    assert!(!exchange(&fp8).is_empty() && exchange(&fp8).iter().all(|config| config["hidden_bytes"] == 6144 * 2));
    assert_eq!(exchange(&fp8), exchange(&bf16));
}

/// The (read, written) bytes per row of the glue kernels, counted by hand from the shapes they handle.
#[test]
fn glue_launches_move_the_hand_counted_bytes() {
    let model = unison(8, 8, 256, false, Glm52MtpMode::FullIndex).unwrap();
    let tree = model.forward.tree();
    // An index query is 32 heads x 128, its key one head; bf16 is 2 bytes, FP8 1, with a 4-byte scale per 128 values.
    let rope_values = 33 * 128 * 2;
    let bytes = [
        ("indexer.key_layer_norm", 128 * 2, 128 * 2),
        // Cos and sin of 64 frequencies are read too.
        ("indexer.rope", rope_values + 2 * 64 * 2, rope_values),
        ("indexer.q_quant", 32 * 128 * 2, 32 * (128 + 4)),
        ("indexer.weight_scale", 32 * (2 + 4), 32 * 4),
        ("indexer.topk_buffer_fill", 0, 2_048 * 4),
        ("indexer.prefill_key_gather", 128 + 4 + 4, 128 + 4),
        ("indexer.decode_pack", 32 * (128 + 4), 32 * (128 + 4)),
        ("indexer.decode_unpack", 2_048 * 4, 2_048 * 4),
        // 64 heads x (512 latent + 64 rope).
        ("attention.query_concat", 64 * 576 * 2, 64 * 576 * 2),
        // 2048 selected 8-byte positions and a 4-byte page entry per 128 of them, to 4-byte ones.
        ("attention.index_remap", 2_048 * 8 + 2_048 / 128 * 4, 2_048 * 4),
        // The token's or position's 8 bytes, and the 6144 bf16 embedding.
        ("mtp.token_embedding", 8 + 6144 * 2, 6144 * 2),
        ("mtp.position_zero_mask", 8 + 6144 * 2, 6144 * 2),
        ("mtp.concat", 2 * 6144 * 2, 2 * 6144 * 2),
    ];
    for (call, read, written) in bytes {
        let configs = call_configs(tree, call);
        assert!(!configs.is_empty(), "{call}: no such call");
        for config in configs {
            assert_eq!((&config["input_bytes_per_token"], &config["output_bytes_per_token"]), (&json!(read), &json!(written)), "{call}");
        }
    }
    assert_eq!(gemm_shape(tree, "mtp.combine"), (6144, 2 * 6144));
}
